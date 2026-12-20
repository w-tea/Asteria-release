"""Identify a previous merge by its recorded output, not by the sidecar's name alone."""
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import stat
from typing import Callable
from uuid import uuid4


@dataclass(frozen=True)
class ArchivedMergeRecipe:
    original: Path
    archive: Path
    content_hash: dict
    recipe: dict

    def belongs_to(self, run: dict) -> bool:
        return (run.get('metadata_path') == str(self.original)
                and run.get('output_content_hash') == self.content_hash
                and run.get('normalized_recipe') == self.recipe)


def recorded_output_matches(payload: dict, output: Path, physical: Path) -> bool | None:
    """None: not enough provenance in this (possibly legacy) document."""
    if payload.get('schema') != 'asteria.merge.v1':
        return None
    recorded = payload.get('output_content_hash')
    if not isinstance(recorded, dict) or recorded.get('algorithm') != 'sha256':
        return None
    digest = recorded.get('value')
    if not isinstance(digest, str) or not re.fullmatch(r'[0-9a-f]{64}', digest):
        return None
    name = payload.get('output_path')
    if not isinstance(name, str) or not name:
        return None
    if Path(name) != output:
        return False
    try:
        with physical.open('rb') as handle:
            size = os.fstat(handle.fileno()).st_size
            return size == recorded.get('file_size') and hashlib.file_digest(handle, 'sha256').hexdigest() == digest
    except FileNotFoundError:
        return False


def is_previous_sidecar(path: Path, output: Path) -> bool:
    return (path != output.with_suffix('.asteria.merge.json')
            and bool(re.fullmatch(r'previous-[0-9a-f]{32}\.asteria\.merge\.json', path.name)))


def archive_previous_recipe(output: Path, backup: Path, move_exclusive: Callable) -> ArchivedMergeRecipe | None:
    sidecar = output.with_suffix('.asteria.merge.json')
    try:
        original = sidecar.lstat()
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(original.st_mode) or backup.is_symlink():
        return None
    try:
        payload = json.loads(sidecar.read_bytes())
    except (ValueError, RecursionError):
        return None
    if not isinstance(payload, dict) or not isinstance(payload.get('recipe'), dict):
        return None
    if recorded_output_matches(payload, output, backup) is not True:
        return None
    now = sidecar.lstat()
    if (original.st_dev, original.st_ino, original.st_size, original.st_mtime_ns) != (
            now.st_dev, now.st_ino, now.st_size, now.st_mtime_ns):
        raise OSError(f'merge recipe changed during overwrite: {sidecar}')
    archive = sidecar.with_name(f'previous-{uuid4().hex}.asteria.merge.json')
    result = ArchivedMergeRecipe(sidecar, archive, payload['output_content_hash'], payload['recipe'])
    move_exclusive(sidecar, archive)
    return result
