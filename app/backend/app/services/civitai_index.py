"""Local ownership index. One background reader per process; no network requests."""
import hashlib
import logging
import os
import sqlite3
from contextlib import closing
from concurrent.futures import Future
from pathlib import Path
from threading import Lock, Thread

from app.services.civitai_ownership import candidates, configured_roots
from app.services.civitai_types import CATEGORIES


def digest_bytes(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def signature(stat):
    return f'{stat.st_dev}:{stat.st_ino}:{stat.st_size}:{stat.st_mtime_ns}'


class DigestIndex:
    _guard = Lock()
    _reading = {}

    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(exist_ok=True, parents=True)
        with closing(sqlite3.connect(path, timeout=15)) as db:
            db.execute('CREATE TABLE IF NOT EXISTS digest(path TEXT PRIMARY KEY, signature TEXT NOT NULL, sha TEXT NOT NULL)')
            db.execute('CREATE TABLE IF NOT EXISTS detector_members(archive TEXT NOT NULL,member TEXT NOT NULL,size INTEGER NOT NULL,PRIMARY KEY(archive,member))')

    def record_members(self, archive, members):
        with closing(sqlite3.connect(self.path, timeout=15)) as db, db:
            db.executemany('INSERT OR REPLACE INTO detector_members VALUES(?,?,?)',[(archive,h,s) for h,s in members])

    def detector_members(self, archives):
        with closing(sqlite3.connect(self.path, timeout=15)) as db:
            return {a:dict(db.execute('SELECT member,size FROM detector_members WHERE archive=?',(a,))) for a in archives}

    def strong_hash(self, path):
        key = os.path.normcase(str(path))
        before = signature(path.stat())
        with closing(sqlite3.connect(self.path, timeout=15)) as db:
            row = db.execute('SELECT sha FROM digest WHERE path=? AND signature=?', (key,before)).fetchone()
            if row:
                return row[0]
            job = (self.path, key, before)
            with self._guard:
                waiting = self._reading.get(job)
                if waiting is None:
                    owner = self._reading[job] = Future()
            if waiting is not None:
                return waiting.result()
            try:
                # A previous reader can finish between our initial lookup and acquiring the slot.
                current = db.execute('SELECT sha FROM digest WHERE path=? AND signature=?', (key,before)).fetchone()
                if current:
                    owner.set_result(current[0])
                    return current[0]
                sha = digest_bytes(path)
                if signature(path.stat()) != before:
                    raise OSError('model_changed_during_read')
                with db:
                    db.execute('INSERT OR REPLACE INTO digest VALUES(?,?,?)', (key,before,sha))
                owner.set_result(sha)
                return sha
            except BaseException as error:
                owner.set_exception(error)
                raise
            finally:
                with self._guard:
                    self._reading.pop(job)


def index_for(config):
    return DigestIndex(config.data_dir / 'cache' / 'civitai-ownership.sqlite')


def warm_roots(kind, roots, index):
    incomplete = set()
    for src, _, _, actual, _ in candidates(kind, roots, incomplete):
        try:
            index.strong_hash(actual)
        except OSError:
            incomplete.add(src.label)
    return incomplete


_lock = Lock()
_pending = {}
_worker = None


def schedule(config, root=None):
    """Coalesce registration and explicit refresh; never block the settings response on model I/O."""
    global _worker
    with _lock:
        key = (config.data_dir, str(root) if root else None)
        _pending[key] = (config, root)
        if _worker is None:
            _worker = Thread(name='civitai-ownership', target=_drain, daemon=True)
            _worker.start()


def _drain():
    global _worker
    while True:
        with _lock:
            if not _pending:
                _worker = None
                return
            config, only = _pending.pop(next(iter(_pending)))
        try:
            index = None
            for kind in CATEGORIES:
                roots = [r for r in configured_roots(config,kind) if r.external and (not only or r.root==Path(only))]
                if roots:
                    index = index or index_for(config)
                    warm_roots(kind, roots, index)
        except (OSError, RuntimeError, sqlite3.Error):
            logging.getLogger(__name__).exception('Could not finish local model ownership index')
