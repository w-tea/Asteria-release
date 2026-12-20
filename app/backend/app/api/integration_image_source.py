"""Resolve the image selected for Eagle or Topaz without substituting another output."""
from collections.abc import Iterable, Iterator
from glob import escape
from pathlib import Path

from fastapi import HTTPException

from app.services.api_errors import INVALID_OUTPUT_IMAGE, OUTPUT_IMAGE_AMBIGUOUS, OUTPUT_IMAGE_NOT_FOUND
from app.services.history import HistoryRepository


_PATH_ERRORS = (TypeError, OSError, ValueError, RuntimeError)
_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}


def _unique(paths: Iterable[Path]) -> Path | None:
    selected = None
    for path in paths:
        if selected is not None and selected != path:
            raise HTTPException(409, detail={"code": OUTPUT_IMAGE_AMBIGUOUS})
        selected = path
    return selected


def _legacy_files(root: Path, name: str) -> Iterator[Path]:
    for entry in root.rglob(escape(name)):
        try:
            resolved = entry.resolve()
            if root in resolved.parents and resolved.is_file():
                yield resolved
        except _PATH_ERRORS:
            continue


def integration_image_source(filename: str, root: Path, db: Path, generation_id: int | None) -> Path:
    try:
        root = root.resolve()
        ref = Path(filename)
        path = (root / ref).resolve()
        bare = filename == ref.name
        if path.suffix.lower() not in _IMAGE_SUFFIXES:
            raise HTTPException(400, detail={"code": INVALID_OUTPUT_IMAGE})
        if generation_id is not None and (bare or root not in path.parents):
            rows = HistoryRepository.get_many_existing(db, [generation_id])
            recorded = [Path(value) for row in rows for value in row["output_paths"] if isinstance(value, str)]
            if bare:
                # Decide identity before checking existence: a missing file is still
                # the selected output, even if an unrelated namesake is available.
                selected = _unique(root / p for p in recorded if Path(p.name) == ref)
                if selected is None:
                    raise HTTPException(404, detail={"code": OUTPUT_IMAGE_NOT_FOUND})
                path = selected.resolve()
            else:
                for saved in recorded:
                    try:
                        if (root / saved).resolve() == path:
                            break
                    except _PATH_ERRORS:
                        continue
                else:
                    raise HTTPException(400, detail={"code": INVALID_OUTPUT_IMAGE})
        elif root not in path.parents:
            raise HTTPException(400, detail={"code": INVALID_OUTPUT_IMAGE})
        elif bare and generation_id is None and not path.exists():
            # Old clients can send just a filename. Preserve unique nested matches,
            # but never interpret the name as a glob or pick the first of several.
            path = _unique(_legacy_files(root, filename))
        if path is not None and path.suffix.lower() in _IMAGE_SUFFIXES and path.exists() and path.is_file():
            return path
    except _PATH_ERRORS as exc:
        raise HTTPException(404, detail={"code": OUTPUT_IMAGE_NOT_FOUND}) from exc
    raise HTTPException(404, detail={"code": OUTPUT_IMAGE_NOT_FOUND})
