"""Reconnect portable image history to verified files after moving the entire app."""
from __future__ import annotations

import json
from pathlib import Path

from PIL import Image


def _matching_file(path: Path, root: Path, row, settings: dict, relative: Path) -> bool:
    if path.resolve(strict=True) != path or not path.is_file() or path.stat().st_nlink != 1:
        return False
    if path.name.endswith(".asteria.json"):
        metadata = json.loads(path.read_text(encoding="utf-8"))
    else:
        metadata = _image_metadata(path)
    return _matches_history(metadata, root, row, settings, relative)


def _image_metadata(path: Path) -> dict:
    with Image.open(path) as image:
        if image.format == "PNG":
            # The sidecar can outlive its original PNG. Require the image's own identity.
            return json.loads(image.info["Asteria"])
        sidecar = path.with_suffix(".asteria.json")
        if sidecar.resolve(strict=True) != sidecar or path.stat().st_mtime_ns > sidecar.stat().st_mtime_ns:
            return {}
        return json.loads(sidecar.read_text(encoding="utf-8"))


def _matches_history(metadata: dict, root: Path, row, settings: dict, relative: Path) -> bool:
    saved = metadata["settings"]
    source = Path(saved["output_root"])
    if (metadata["schema"] != "asteria.generation.v1" or metadata["generation_id"] != row["id"]
            or metadata["profile"] != row["profile"] or saved["seed"] != settings["seed"]
            or not source.is_absolute() or source.parts[-2:] != ("data", "outputs")
            or Path(metadata["image_path"]).relative_to(source) != relative):
        return False
    # On a second move the embedded path still describes the first location.
    for entry in settings.get("primary_outputs", []):
        if entry.get("runtime_job_id") and Path(entry["path"]) == root / relative:
            return any(p.get("runtime_job_id") == entry["runtime_job_id"]
                       and Path(p["path"]) == source / relative for p in saved["primary_outputs"])
    return bool(row["prompt"]) and metadata.get("prompt") == row["prompt"]


def relocated_payload(row, data: Path, paths: list[str]):
    """Return a complete replacement for this row, or leave the original registration alone."""
    settings = json.loads(row["settings_json"])
    old = Path(settings["output_root"])
    current = data / "outputs"
    if (not old.is_absolute() or old == current or old.parts[-2:] != ("data", "outputs")
            or old.anchor.startswith(("//", "\\\\")) or ".." in old.parts):
        return None
    replacements = {}
    # A registered sidecar identifies the paired image, not the JSON path itself.
    pairs = {Path(p).with_suffix(".asteria.json"): Path(p) for p in paths if not p.endswith(".asteria.json")}
    for raw in paths:
        original = Path(raw)
        relative = original.relative_to(old)
        if ".." in relative.parts or any(":" in part for part in relative.parts):
            return None
        moved = current / relative
        image = pairs[original] if original.name.endswith(".asteria.json") else original
        if not _matching_file(moved, old, row, settings, image.relative_to(old)):
            return None
        try:
            original.stat()
        except FileNotFoundError:
            replacements[raw] = str(moved)
        else:
            return None
    settings["output_root"] = str(current)
    if settings.get("output_directory"):
        directory = Path(settings["output_directory"]).relative_to(old)
        if ".." in directory.parts:
            return None
        settings["output_directory"] = str(current / directory)
    artifacts = json.loads(row["artifacts_json"])
    for item in [*artifacts, *settings.get("primary_outputs", [])]:
        if item.get("path") in replacements:
            item["path"] = replacements[item["path"]]
    return tuple(json.dumps(value, ensure_ascii=False) for value in
                 (settings, [replacements[p] for p in paths], artifacts))
