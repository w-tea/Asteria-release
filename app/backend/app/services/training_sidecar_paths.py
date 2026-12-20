"""Match dataset sidecars without assigning one file to several images."""
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import re


def is_caption_file_suffix(value: object) -> bool:
    """A single caption suffix, never a path. Length policy belongs to the writer."""
    return isinstance(value, str) and re.fullmatch(r"\.[A-Za-z0-9_-]+", value) is not None


def _suffixes(path: Path) -> list[tuple[str, ...]]:
    parts = tuple(p for p in path.parts if p != path.anchor)
    return [parts[-length:] for length in range(1, len(parts) + 1)]


def _key(parts: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(part.casefold() for part in parts)


class TrainingSidecarPaths:
    def __init__(self, images: dict[str, Path]) -> None:
        self.images = {item: path for item, path in images.items() if path.stem and path.name not in (".", "..")}
        self.keys = {item: _suffixes(path.with_suffix("")) for item, path in self.images.items()}
        self.adjacent_counts = Counter(path.with_suffix("") for path in self.images.values())
        self.counts = Counter(_key(key) for keys in self.keys.values() for key in keys)
        # Extra directory information is needed only when even the full stem clashes
        # (e.g. portrait.jpg and portrait.png). Keep exports reusable in a new dataset.
        for item, keys in self.keys.items():
            if self.counts[_key(keys[-1])] > 1:
                path = self.images[item]
                qualified = path.parent / ("by-extension-" + path.suffix[1:]) / path.stem
                extra = _suffixes(qualified)[1:]
                keys.extend(extra)
                self.counts.update(_key(key) for key in extra)
        self.output: dict[str, Path] = {}
        for item, keys in self.keys.items():
            for key in keys:
                if self.counts[_key(key)] == 1:
                    break
            else:
                # Only an indistinguishable duplicate needs a record-specific address.
                directory = "item-" + sha256(item.encode()).hexdigest()
                key = (directory, images[item].stem)
                while self.counts[_key(key)]:
                    key = (directory, *key)
                keys.append(key)
                self.counts[_key(key)] = 1
            self.output[item] = Path(*key)

    def match(self, directory: Path, files: list[Path], extension: str) -> tuple[dict[str, Path], set[str]]:
        by_suffix = defaultdict(set)
        for source in files:
            rel = source.relative_to(directory)
            for key in _suffixes(rel.with_name(rel.name[:-len(extension)])):
                by_suffix[_key(key)].add(source)
        found: dict[str, Path] = {}
        ambiguous = set()
        for item, keys in self.keys.items():
            candidates = by_suffix.get(_key(keys[0]), [])
            if not candidates:
                continue
            # Selecting the actual image directory works even without recursive scanning.
            adjacent = self.images[item].with_name(self.images[item].stem + extension)
            if self.adjacent_counts[self.images[item].with_suffix("")] == 1 and adjacent in candidates:
                found[item] = adjacent
                continue
            for key in reversed(keys):
                normalized = _key(key)
                matches = by_suffix.get(normalized, ())
                if self.counts[normalized] == 1 and len(matches) == 1:
                    found[item] = next(iter(matches))
                    break
            else:
                ambiguous.add(item)
        # An adjacent match and a relative match must not claim the same caption.
        uses = Counter(found.values())
        for item, path in list(found.items()):
            if uses[path] != 1:
                del found[item]
                ambiguous.add(item)
        assigned = set(found.values())
        ambiguous = {item for item in ambiguous if
                     by_suffix[_key(self.keys[item][0])] - assigned}
        return found, ambiguous
