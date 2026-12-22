"""Version-matched metadata kept in Asteria, never next to a user's model."""
from contextlib import closing
from dataclasses import replace
from io import BytesIO
import sqlite3
import re
import logging
from urllib.parse import urlsplit

import httpx
from PIL import Image, ImageOps

from app.services.civitai_catalog import _public_thumbnail
from app.services.civitai_index import DigestIndex, signature
from app.services.model_description import plain
from app.services.civitai_types import CATEGORIES, accepts_file


def public_image_redirect(url):
    parts=urlsplit(url)
    return (parts.scheme=='https' and parts.netloc=='blobs-b2.civitai.com'
            and not parts.query and not parts.fragment
            and re.fullmatch(r'/file/blobs-managed-public/[\w-]+\.(?:jpg|jpeg|png|webp|avif)',parts.path,re.I) is not None)


def thumbnail_bytes(url):
    # Civitai's image service can hand off a public still to its blob CDN.
    # Both requests are unauthenticated; this never follows a third destination.
    for hop in range(2):
        with httpx.stream('GET', url, timeout=18, follow_redirects=False) as response:
            if hop==0 and response.is_redirect and public_image_redirect(response.headers.get('location','')):
                url=response.headers['location']
                continue
            response.raise_for_status()
            data = bytearray()
            for part in response.iter_bytes(65536):
                data.extend(part)
                if len(data) > 6*1024**2:
                    raise ValueError('thumbnail_too_large')
            return data


def _db(data):
    return data / 'model-library' / 'civitai.sqlite'


def import_fields(data, item, digest, version, *, thumbnail=thumbnail_bytes, description='',
                  fields=frozenset({'preview', 'description', 'words'})):
    kind = next((k for k,c in CATEGORIES.items() if c==item.type),None)
    if not kind or not any(
        accepts_file(kind,version.get('model',{}).get('type'),f) and (f.get('hashes',{}).get('SHA256') or '').lower()==digest for f in version.get('files',[])
    ):
        raise ValueError('model_file_changed')
    before = signature(item.path.stat())
    index=DigestIndex(data/'cache/civitai-ownership.sqlite')
    actual=index.strong_hash(item.path)
    if actual != digest and (kind!='Detection' or actual not in index.detector_members([digest])[digest]):
        raise ValueError('model_file_changed')
    desc = (plain(version.get('description')) or plain(description)) if 'description' in fields else None
    words = None
    if 'words' in fields:
        words = ', '.join(dict.fromkeys(s.strip() for s in (version.get('trainedWords') or []) if isinstance(s,str) and s.strip()))
    url = _public_thumbnail(version.get('images')) if 'preview' in fields else None
    image = None
    preview_failed = False
    if url:
        try:
            with Image.open(BytesIO(thumbnail(url))) as src:
                if src.width*src.height > 16_000_000:
                    raise ValueError('thumbnail_too_large')
                im = ImageOps.exif_transpose(src).convert('RGBA')
                im.thumbnail((384,384))
                buf=BytesIO()
                im.save(buf,'PNG')
                image=buf.getvalue()
        except (OSError, httpx.HTTPError, ValueError, Image.DecompressionBombError):
            preview_failed = True
    if signature(item.path.stat()) != before:
        raise ValueError('model_file_changed')
    path = _db(data)
    path.parent.mkdir(parents=True,exist_ok=True)
    with closing(sqlite3.connect(path,timeout=15)) as db, db:
        db.execute('CREATE TABLE IF NOT EXISTS info(asset TEXT PRIMARY KEY, fingerprint TEXT NOT NULL, sha TEXT NOT NULL, version INTEGER NOT NULL, description TEXT, words TEXT, image BLOB)')
        db.execute('''INSERT INTO info VALUES(?,?,?,?,?,?,?) ON CONFLICT(asset) DO UPDATE SET
            fingerprint=excluded.fingerprint,sha=excluded.sha,version=excluded.version,
            description=COALESCE(excluded.description,CASE WHEN excluded.sha=info.sha THEN info.description END),
            words=COALESCE(excluded.words,CASE WHEN excluded.sha=info.sha THEN info.words END),
            image=COALESCE(excluded.image,CASE WHEN excluded.sha=info.sha AND (excluded.version=info.version OR ?) THEN info.image END)''',
            (item.stable_model_id,item.fingerprint_value,digest,version['id'],desc,words,image,'preview' not in fields))
    return {'preview':image is not None,'preview_failed':preview_failed,'description':bool(desc),'words':bool(words)}


def _rows(data):
    path = _db(data)
    if not path.is_file():
        return {}
    try:
        with closing(sqlite3.connect(path,timeout=2)) as db:
            return {(asset,fp):{k:v for k,v in [('description',desc),('trained_words',words),('civitai_preview',str(version) if preview else '')] if v}
                    for asset,fp,version,desc,words,preview in db.execute('SELECT asset,fingerprint,version,description,words,image IS NOT NULL FROM info')}
    except sqlite3.DatabaseError:
        logging.getLogger(__name__).warning('Could not read supplemental model metadata',exc_info=True)
        return {}


def supplement_for(data,item):
    return _rows(data).get((item.stable_model_id,item.fingerprint_value),{})


def apply_supplements(data,items):
    records = _rows(data)
    if not records:
        return items
    from app.services.model_library import ModelLibraryScanner
    def merged(item):
        fields=records.get((item.stable_model_id,item.fingerprint_value))
        if not fields:
            return item
        manual = item.metadata
        sidecar = item.path.with_name(item.path.stem+'.cm-info.json')
        if item.source=='external' and sidecar.is_file() and sidecar.resolve().parent==item.path.resolve().parent:
            # Read existing metadata only; never create sidecars on external drives.
            manual = {**ModelLibraryScanner(item.path.parent)._sidecar_metadata_for(item.path), **manual}
            manual.pop('preview_image_path',None)  # External preview uses the registered asset endpoint.
        return replace(item,metadata={**fields,**manual})
    return [merged(item) for item in items]


def saved_preview(data,item):
    path = _db(data)
    if path.is_file():
        with closing(sqlite3.connect(path,timeout=15)) as db:
            row=db.execute('SELECT image FROM info WHERE asset=? AND fingerprint=?',(item.stable_model_id,item.fingerprint_value)).fetchone()
            if row:
                return row[0]
