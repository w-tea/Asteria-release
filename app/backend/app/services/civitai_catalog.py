"""Read public Civitai metadata. Never send local paths, names, or model hashes."""
from __future__ import annotations

import re
from functools import partial
from typing import Literal
from urllib.parse import parse_qs, urlsplit

import httpx
from app.services.civitai_types import CATEGORIES, accepts_file


class InvalidSearch(ValueError):
    pass


Site = Literal["com", "red"]
SITES = {"com": "civitai.com", "red": "civitai.red"}


def _public_thumbnail(images):
    """A public still for this version; never open the image or its original here."""
    for img in images or []:
        if img.get("type") != "image" or img.get("nsfwLevel") != 1:
            continue
        url = img.get("url") or ""
        match = re.fullmatch(r"https://image\.civitai\.com/([\w-]+)/([0-9a-fA-F-]{36})/[^/?#]+/([^/?#]+)", url)
        if match:
            tenant, asset, name = match.groups()
            return f"https://image.civitai.com/{tenant}/{asset}/width=320/{name}"
    return None


def _get(route, params, *, site: Site = "com"):
    url = f"https://{SITES[site]}/api/v1/{route}"
    headers = {"User-Agent": "Asteria/1.2 (model library)", "Accept": "application/json"}
    response = httpx.get(url, params=params, timeout=20, headers=headers)
    if response.status_code in {401,403}:
        from app.services.civitai_download import account_header
        header = account_header()
        if header:
            response = httpx.get(url, params=params, timeout=20, headers={**headers, "Authorization": header})
    response.raise_for_status()
    return response.json()


def list_models(query: str, kind: str, field: str, cursor: str | None, get=None, *, site: Site = "com") -> dict:
    query = query.strip()
    if kind not in CATEGORIES or field not in {"name", "tag"}:
        raise InvalidSearch()
    parts = urlsplit(query) if "://" in query else None
    if parts:
        match = re.fullmatch(r"/models/(\d+)(?:/[^/]*)?/?", parts.path)
        host = parts.netloc.lower().removeprefix("www.")
        if parts.scheme != "https" or host not in SITES.values() or not match:
            raise InvalidSearch()
        site = next(key for key, domain in SITES.items() if domain == host)
        model_id = match[1]
        version = parse_qs(parts.query).get("modelVersionId", [None])[0]
        if version is not None and not version.isdecimal():
            raise InvalidSearch()
        read = get or partial(_get, site=site)
        rows, next_cursor = [read("models/" + model_id, {})], None
    else:
        version = None
        params = {"types": kind, "limit": 12}
        if query and kind == "Detection":
            params["types"] = ["Detection", "Other"]
        if query:
            params["tag" if field == "tag" else "query"] = query
        if cursor:
            params["cursor"] = cursor
        read = get or partial(_get, site=site)
        data = read("models", params)
        rows = data["items"]
        next_url = (data.get("metadata") or {}).get("nextPage") or ""
        next_cursor = parse_qs(urlsplit(next_url).query).get("cursor", [None])[0]
    items = []
    for model in rows:
        parent = model.get("type")
        if parent != kind and not (kind == "Detection" and parent == "Other" or kind == "VAE" and parts):
            continue
        versions = []
        thumbnail = None
        for v in model.get("modelVersions") or []:
            if version is not None and str(v["id"]) != version:
                continue
            if thumbnail is None:
                thumbnail = _public_thumbnail(v.get("images"))
            files = []
            for f in v.get("files") or []:
                if not accepts_file(kind, parent, f):
                    continue
                digest = (f.get("hashes") or {}).get("SHA256") or ""
                size = f.get("sizeKB")
                files.append({"name": f["name"], "sha256": digest.lower() if re.fullmatch("[a-fA-F0-9]{64}", digest) else None,
                              "bytes": round(size * 1024) if isinstance(size,(float,int)) and size > 0 else None})
            if parent == kind or files:
                entry = {"id": v["id"], "name": v.get("name") or str(v["id"]), "files": files}
                base = v.get("baseModel")
                if isinstance(base, str) and base.strip():
                    entry["base_model"] = base.strip()
                versions.append(entry)
        if versions or (parent == kind and version is None):
            items.append({"id": model["id"], "name": model["name"], "kind": kind, "site": site, "versions": versions,
                          "thumbnail": thumbnail, "version_id": int(version) if version else None})
    return {"items": items, "next_cursor": next_cursor, "site": site}
