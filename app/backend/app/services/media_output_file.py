"""Publish a complete payload in its destination directory, never a partial file."""
import os
from pathlib import Path
from uuid import uuid4


def publish_media_bytes(path: Path, data: bytes) -> None:
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        temporary.write_bytes(data)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
