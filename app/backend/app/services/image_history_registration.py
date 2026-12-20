"""Publish a completed image to its original history row, independently of the renderer."""
from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
from pathlib import Path
from uuid import UUID

from app.services.atomic_json import write_json_atomic
from app.services.history import HistoryRepository

log = logging.getLogger(__name__)
PENDING = "history_registration_pending"
OWNER = "_pending_image_owner"
_ERRORS = (OSError, ValueError, TypeError, RuntimeError, KeyError, sqlite3.Error)


def _folder(history: HistoryRepository) -> Path:
    directory = history.db_path.parent.resolve() / "pending-image-history"
    if directory.resolve() != directory:
        raise ValueError("image registration directory is redirected")
    return directory


def _receipt(history: HistoryRepository, token: str) -> Path:
    if UUID(token).hex != token:
        raise ValueError("invalid image registration identity")
    path = _folder(history) / (token + ".json")
    if path.resolve() != path:
        raise ValueError("image registration receipt is redirected")
    return path


def _fingerprint(root: Path, path: Path) -> str:
    if not path.is_absolute() or path.resolve(strict=True) != path or not path.is_relative_to(root):
        raise ValueError("output is not in the recorded directory")
    if not path.is_file():
        raise ValueError("output is not a regular file")
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _commit(history, identity, settings, paths, token):
    with history.publication() as con:
        row = con.execute("select settings_json, output_paths_json from generations where id=? and media_kind='image'",
                          (identity,)).fetchone()
        # An export can finish the exact same registration before the producer returns.
        if row and json.loads(row[0]) == settings and json.loads(row[1]) == paths:
            return
        if not row or json.loads(row[0]).get(OWNER) != token:
            raise ValueError("generation no longer owns this registration")
        history.update_output_paths(identity, paths)
        history.update_settings(identity, settings)


def _forget(path: Path):
    try:
        path.unlink(missing_ok=True)
    except OSError:
        log.warning("Could not retire the completed registration receipt %s", path.name)


def register_saved_images(history: HistoryRepository, identity: int, settings: dict,
                          paths: list[str], token: str) -> None:
    """Persist enough to recover even when SQLite cannot make *any* further writes."""
    root = Path(settings["output_root"])
    final = {k: v for k, v in settings.items() if k not in (PENDING, OWNER)}
    files = []
    for raw in paths:
        try:
            digest = _fingerprint(root, Path(raw))
        except _ERRORS:
            # A missing optional output does not prevent the normal registration.
            # Never accept a subsequently created file in its place during recovery.
            digest = None
        files.append({"path": raw, "sha256": digest})
    record = {"version": 1, "id": identity, "root": str(root), "settings": final, "files": files}
    try:
        receipt = _receipt(history, token)
        write_json_atomic(receipt, record)
    except (OSError, ValueError):
        # The history DB may still be writable. If it is not, surface the failure
        # rather than promise recovery for a receipt we could not persist.
        _commit(history, identity, final, paths, token)
        settings.pop(PENDING, None)
        return
    else:
        try:
            _commit(history, identity, final, paths, token)
        except _ERRORS:
            settings[PENDING] = True
            try:
                with history.publication() as con:
                    con.execute("""update generations set settings_json=? where id=?
                        and json_extract(settings_json, '$._pending_image_owner')=?""",
                        (json.dumps({**settings, OWNER: token}, ensure_ascii=False), identity, token))
            except _ERRORS:
                pass  # The initial row already records the pending state; the receipt is independent.
            log.warning("Image files saved; history registration deferred for generation %s", identity)
            return
    settings.pop(PENDING, None)
    _forget(receipt)


def _records(history):
    try:
        records = list(_folder(history).glob("*.json"))
    except _ERRORS:
        log.warning("Could not read the image registration directory", exc_info=True)
        return
    for file in records:
        try:
            token = file.stem
            if _receipt(history, token) != file:
                continue
            obj = json.loads(file.read_text("utf8"))
            if (obj["version"] != 1 or type(obj["id"]) is not int
                    or not isinstance(obj["settings"], dict) or not Path(obj["root"]).is_absolute()
                    or not isinstance(obj["files"], list)
                    or any(not isinstance(entry, dict) or not isinstance(entry.get("path"), str)
                           or "sha256" not in entry for entry in obj["files"])):
                raise ValueError("invalid image registration receipt")
            yield file, token, obj
        except _ERRORS:
            log.warning("Could not read image registration receipt %s", file.name)


def pending_paths(history: HistoryRepository) -> set[Path]:
    """Only protects against deletion. Never used to grant access to a file."""
    paths = set()
    for _, _, record in _records(history):
        root = Path(record["root"])
        for entry in record["files"]:
            path = Path(entry["path"])
            if path.is_absolute() and path.is_relative_to(root):
                paths.add(path)
    return paths


def recover_image_history(history: HistoryRepository, generation_id: int | None = None) -> None:
    for file, token, record in _records(history):
        identity = record["id"]
        if generation_id is not None and generation_id != identity:
            continue
        try:
            row = history.get(identity)
            if not row or row["settings"].get(OWNER) != token:
                # Already committed, explicitly deleted, or a different row after restore.
                _forget(file)
                continue
            root = Path(row["settings"]["output_root"]).resolve(strict=True)
            settings = record["settings"]
            if str(root) != record["root"] or settings["output_root"] != record["root"]:
                raise ValueError("saved output directory does not match")
            if not record["files"]:
                raise ValueError("no saved output to recover")
            paths = []
            for entry in record["files"]:
                path = Path(entry["path"])
                if not entry["sha256"] or _fingerprint(root, path) != entry["sha256"]:
                    raise ValueError("saved file does not match")
                paths.append(str(path))
            _commit(history, identity, settings, paths, token)
            _forget(file)
        except _ERRORS:
            log.warning("Saved files for generation %s still await registration", identity, exc_info=True)
