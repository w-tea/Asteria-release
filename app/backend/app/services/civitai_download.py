"""Select a published model file by version and digest, never by a client-provided URL."""
from pathlib import Path, PureWindowsPath
import re
from urllib.parse import urlsplit
from urllib.request import Request

from app.core.config import AppConfig
from app.services.civitai_catalog import _get, Site, SITES
from app.services.managed_artifacts import ManagedArtifactSpec, _strict_https_open
from app.services.model_library import MODEL_TYPE_EXTENSIONS
from app.services.civitai_types import CATEGORIES, DIRECTORIES, accepts_file
from app.services.windows_secrets import WindowsSecretStore, _dpapi_protect, _dpapi_unprotect


def key_path():
    return AppConfig().secret_dir / "civitai-key.dpapi"


def download_denial_code() -> str:
    # Called only after Civitai refuses the request; never gate a public download.
    return "model_download_access_denied" if key_path().is_file() else "civitai_key_missing"


def store_key(key: str) -> None:
    key = key.strip()
    if not key or not key.isascii() or not key.isprintable():
        raise ValueError("invalid_key")
    WindowsSecretStore._write_atomic(key_path(), _dpapi_protect(key.encode("ascii")))


def account_header() -> str | None:
    path = key_path()
    return "Bearer " + _dpapi_unprotect(path.read_bytes()).decode("ascii") if path.is_file() else None


def open_model_file(request: Request, *, timeout: float):
    parts = urlsplit(request.full_url)
    if parts.scheme != "https" or parts.netloc.lower() not in SITES.values():
        raise ValueError("unexpected_download_host")
    header = account_header()
    if header:
        # Unredirected headers are intentionally omitted from the CDN request.
        request.add_unredirected_header("Authorization", header)
    return _strict_https_open(request, timeout=timeout)


def select_download(root: Path, kind: str, version_id: int, digest: str, get=None, *, site: Site = "com") -> ManagedArtifactSpec:
    route = f"model-versions/{version_id}"
    v = get(route, {}) if get else _get(route, {}, site=site)
    if v.get("id") != version_id or kind not in CATEGORIES:
        raise ValueError("model_file_changed")
    category = CATEGORIES[kind]
    for file in v.get("files") or []:
        if not accepts_file(kind, v.get("model", {}).get("type"), file) or (file.get("hashes", {}).get("SHA256") or "").lower() != digest:
            continue
        name = file["name"]
        archive = kind == "Detection" and Path(name).suffix.lower() == ".zip"
        if (not name or PureWindowsPath(name).name != name or PureWindowsPath(name).is_reserved()
                or re.search(r'[<>:"/\\|?*\x00-\x1f]', name) or name.endswith((" ", "."))
                or not archive and Path(name).suffix.lower() not in MODEL_TYPE_EXTENSIONS[category]):
            raise ValueError("unsupported_model_file")
        url = file["downloadUrl"]
        parts = urlsplit(url)
        if (parts.scheme != "https" or parts.netloc.lower() not in SITES.values()
                or parts.path != f"/api/download/models/{version_id}"):
            raise ValueError("model_file_changed")
        # The API can return a shared canonical link. Keep the selected site and file qualifiers.
        url = parts._replace(netloc=SITES[site], fragment="").geturl()
        target = root / ".civitai-archives" / (digest+".zip") if archive else root / DIRECTORIES[kind] / name
        if target.exists() and not archive:
            raise FileExistsError(name)
        size = round(float(file["sizeKB"]) * 1024)
        if size < 1:
            raise ValueError("model_file_changed")
        return ManagedArtifactSpec(1, f"civitai-{version_id}-{digest}", url, target, None,
                                   digest, "file", require_https=True, max_size=size+1024, create_only=True)
    raise ValueError("model_file_changed")
