"""Locate already registered media; historical roots never select a write destination."""
from collections.abc import Iterable
from pathlib import Path

from app.services.history import HistoryRepository
from app.services.user_settings import resolve_current_output_root


def known_output_roots(data_dir: Path, items: list[dict] | None = None) -> set[Path]:
    if items is None:
        items = HistoryRepository(data_dir / "asteria.db").list_all()
    return resolve_recorded_output_roots(data_dir, (
        str(value) for item in items for key in ("output_root", "output_directory")
        if (value := item["settings"].get(key))
    ))


def resolve_recorded_output_roots(data_dir: Path, values: Iterable[str]) -> set[Path]:
    roots: set[Path] = set()
    def include(value: Path | str) -> None:
        try:
            roots.add(Path(value).resolve())
        except (TypeError, OSError, ValueError, RuntimeError):
            pass

    include(resolve_current_output_root(data_dir))
    for value in values:
        include(value)
    return roots


def derived_image_read_roots(item: dict, artifact_id: str) -> set[Path]:
    """Only the requested registered derivative can use its own recorded destination."""
    entries = (item.get("settings") or {}).get("derived_outputs")
    if not isinstance(entries, list):
        return set()
    path = next((a.get("path") for a in item.get("artifacts", []) if isinstance(a, dict)
                 and a.get("kind") == "image" and a.get("artifact_id") == artifact_id), None)
    if not isinstance(path, str) or path not in item.get("output_paths", []):
        return set()
    for entry in entries:
        if not isinstance(entry, dict) or entry.get("path") != path or entry.get("adapter") != "topaz":
            continue
        root, directory = entry.get("output_root"), entry.get("output_directory")
        if not isinstance(root, str) or not isinstance(directory, str):
            continue
        source, root, directory = Path(path), Path(root), Path(directory)
        if root.is_absolute() and source.parent == directory and root in source.parents and ".." not in source.parts:
            return {root}
    return set()
