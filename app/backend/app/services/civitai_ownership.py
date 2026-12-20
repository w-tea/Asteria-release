"""Check every enabled model folder, including files shadowed in the selection UI."""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path

from app.services.external_model_libraries import ExternalModelLibraryRepository
from app.services.model_library import MODEL_TYPE_DIRECTORIES, MODEL_TYPE_EXTENSIONS
from app.services.model_storage import resolve_model_root
from app.services.civitai_types import CATEGORIES


@dataclass(frozen=True)
class SearchRoot:
    label: str
    root: Path | None
    folders: tuple[str, ...]
    external: bool


def configured_roots(config, kind: str):
    category = CATEGORIES[kind]
    root = resolve_model_root(data_dir=config.data_dir, fallback=config.model_dir)
    roots = [SearchRoot("Asteria", root, MODEL_TYPE_DIRECTORIES[category], False)]
    registry = ExternalModelLibraryRepository(config.data_dir / "config/external-model-libraries.json")
    for item in registry.list():
        if item.enabled and item.mappings.get(category):
            roots.append(SearchRoot(item.display_name, Path(item.path) if item.path else None,
                                    item.mappings[category], True))
    return roots


def candidates(kind: str, roots: list[SearchRoot], incomplete: set[str]):
    extensions = MODEL_TYPE_EXTENSIONS[CATEGORIES[kind]]
    for src in roots:
        seen = set()
        def mark_unreadable(_):
            incomplete.add(src.label)
        try:
            if src.root is None:
                incomplete.add(src.label)
                continue
            root = src.root.resolve(strict=True)
            if not root.is_dir():
                incomplete.add(src.label)
                continue
        except OSError:
            incomplete.add(src.label)
            continue
        for folder in src.folders:
            base = root / folder
            try:
                base.stat()
            except FileNotFoundError:
                continue  # Most layouts have several optional alternative directories.
            except OSError:
                incomplete.add(src.label)
                continue
            for here, dirs, names in os.walk(base, followlinks=True, onerror=mark_unreadable):
                try:
                    directory = Path(here)
                    real = directory.resolve(strict=True)
                    if (src.external and not real.is_relative_to(root)) or real in seen:
                        dirs.clear()
                        continue
                    seen.add(real)
                except (OSError, RuntimeError):
                    dirs.clear()
                    incomplete.add(src.label)
                    continue
                for name in names:
                    p = directory / name
                    if p.suffix.casefold() not in extensions:
                        continue
                    try:
                        actual = p.resolve(strict=True)
                        if src.external and not actual.is_relative_to(root):
                            continue
                        yield src, root, p, actual, actual.stat()
                    except (OSError, RuntimeError):
                        incomplete.add(src.label)


def match_files(kind: str, roots: list[SearchRoot], wanted: dict[str, int | None], hasher):
    matches, incomplete = {}, set()
    if not wanted:
        return {"matches": {}, "incomplete": []}
    members = hasher.detector_members(wanted) if kind=="Detection" and hasattr(hasher,"detector_members") else {}
    owner_by_member = {}
    for archive, entries in members.items():
        for digest in entries:
            owner_by_member.setdefault(digest, []).append(archive)
    sizes = {size for size in wanted.values() if size is not None} | {s for entries in members.values() for s in entries.values()}
    rounded = {size for size in sizes if size % 1024 == 0}
    for src, root, path, actual, before in candidates(kind, roots, incomplete):
        size = before.st_size
        if None not in wanted.values() and size not in sizes and not any(abs(size - s) <= 1024 for s in rounded):
            continue
        try:
            digest = hasher.strong_hash(actual).lower()
            after = path.stat()
            if (before.st_dev, before.st_ino, size, before.st_mtime_ns) != (
                    after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns):
                incomplete.add(src.label)
            else:
                for owner in ([digest] if digest in wanted else []) + owner_by_member.get(digest, []):
                    row={"library": src.label, "path": path.relative_to(root).as_posix(), "selection_path": str(actual if src.external else path)}
                    if owner != digest:
                        row["member_sha256"] = digest
                    matches.setdefault(owner, []).append(row)
        except (OSError, RuntimeError):
            incomplete.add(src.label)
    return {"matches": matches, "incomplete": sorted(incomplete)}
