"""Extend the native checkpoint lists only where distinct files share a loader name."""
import hashlib
import os
import time


_FAMILIES = {"checkpoints", "diffusion_models"}
_PREFIX = "@asteria:"


def _key(file):
    canonical = os.path.realpath(file)
    identity = os.path.normcase(canonical)
    digest = hashlib.sha256(os.fsencode(identity)).hexdigest()
    return os.path.join(_PREFIX + digest, os.path.basename(canonical))


def install(folders):
    if getattr(folders.get_full_path, "_asteria_exact_models", False):
        return
    native_scan = folders.get_filename_list_
    native_path = folders.get_full_path
    known = {}

    def scan(category):
        category = folders.map_legacy(category)
        if category not in _FAMILIES:
            return native_scan(category)
        # Keep native directory traversal, filtering and cache invalidation. Collect
        # the source directory before the engine flattens names into a single set.
        roots, extensions = folders.folder_names_and_paths[category]
        seen, aliases, modified, names = {}, {}, {}, set()
        for root in roots:
            files, times = folders.recursive_search(root, excluded_dir_names=[".git"])
            modified.update(times)
            for name in folders.filter_files_extensions(files, extensions):
                folded = os.path.normcase(name)
                names.add(name)
                previous = seen.setdefault(folded, (root, name))
                if previous != (root, name):
                    for directory, entry in (previous, (root, name)):
                        file = os.path.join(directory, entry)
                        aliases[_key(file)] = (directory, file)
        known[category] = aliases
        # Preserve the native first/default choice.
        return sorted(names) + sorted(aliases), modified, time.perf_counter()

    def resolve(category, name):
        category = folders.map_legacy(category)
        if category not in _FAMILIES or not name.startswith(_PREFIX):
            return native_path(category, name)
        # Resolve only filenames discovered in registered folders. Never derive a
        # path from a caller-provided token or silently try the short name instead.
        name = name.replace("/", os.sep)
        if name not in known.get(category, {}):
            folders.get_filename_list(category)
        match = known.get(category, {}).get(name)
        if not match:
            return None
        directory, file = match
        if directory not in folders.get_folder_paths(category):
            return None
        base, target = os.path.realpath(directory), os.path.realpath(file)
        try:
            contained = os.path.commonpath((base, target)) == base
        except ValueError:
            return None
        return target if contained and _key(file) == name and os.path.isfile(target) else None

    resolve._asteria_exact_models = True
    folders.get_filename_list_, folders.get_full_path = scan, resolve
    for category in _FAMILIES:
        folders.filename_list_cache.pop(category, None)
