"""Keep uncomposited images out of the finished-output list, but available from their failed history."""
import hashlib
import os
import re
from pathlib import Path
from uuid import uuid4

from PIL import Image

from app.services.image_check_recovery import move_without_replacement
from app.services.media_artifacts import file_sha256


DIRECTORY = ".inpaint-uncomposited"
FORMATS = {"PNG": ("png", "image/png"), "JPEG": ("jpg", "image/jpeg"), "WEBP": ("webp", "image/webp")}


def retain_image(source: Path, *, work: Path, root: Path) -> dict | None:
    """Only move an actual engine output from this job, never a user input path."""
    root = root.resolve(strict=True)
    if source.parent != work or source.resolve(strict=True) != source or not source.is_relative_to(root):
        raise ValueError("invalid inpaint recovery source")
    try:
        with Image.open(source) as image:
            encoding = FORMATS.get(image.format)
            image.verify()
    except (OSError, ValueError, SyntaxError):
        return None
    if not encoding:
        return None
    directory = root / DIRECTORY
    directory.mkdir(exist_ok=True)
    if directory.resolve(strict=True) != directory:
        raise ValueError("invalid inpaint recovery directory")
    ext, mime = encoding
    filename = f"{uuid4().hex}.{ext}"
    record = {"filename": filename, "mime_type": mime, "sha256": file_sha256(source), "size": source.stat().st_size}
    move_without_replacement(source, directory / filename)
    return record


def registered_images(item: dict):
    settings = item.get("settings") or {}
    if item.get("status") != "failed" or not isinstance(settings, dict) or settings.get("failure_code") != "inpaint_composite_failed":
        return
    output = settings.get("output_root")
    if not isinstance(output, str) or not Path(output).is_absolute():
        return
    root = Path(output)
    for entry in settings.get("uncomposited_images") or ():
        if not isinstance(entry, dict):
            continue
        name = entry.get("filename")
        if isinstance(name, str) and re.fullmatch(r"[0-9a-f]{32}\.(png|jpg|webp)", name):
            yield root / DIRECTORY / name, entry


def open_image(item: dict, index: int):
    images = list(registered_images(item))
    if not 0 <= index < len(images):
        raise FileNotFoundError
    return open_registered_image(*images[index]), images[index][1]


def open_registered_image(path: Path, record: dict):
    if path.resolve(strict=True) != path:
        raise FileNotFoundError
    source = path.open("rb")
    try:
        if (record.get("mime_type") != {"png": "image/png", "jpg": "image/jpeg", "webp": "image/webp"}.get(path.suffix[1:])
                or os.fstat(source.fileno()).st_size != record.get("size")
                or hashlib.file_digest(source, "sha256").hexdigest() != record.get("sha256")):
            raise FileNotFoundError
        source.seek(0)
        return source
    except BaseException:
        source.close()
        raise
