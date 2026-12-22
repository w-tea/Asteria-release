from pathlib import Path
from typing import Annotated, Literal

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse, Response
import httpx
from pydantic import BaseModel, Field

from app.core.config import AppConfig
from app.services.civitai_catalog import InvalidSearch, Site, list_models, _get
from app.services.civitai_supplements import import_fields, plain, saved_preview
from app.services.civitai_ownership import configured_roots, match_files
from app.services.civitai_index import index_for
from app.services.civitai_download import download_denial_code, key_path, select_download, store_key
from app.services.model_storage import resolve_model_root
from app.services.external_model_libraries import ExternalModelLibraryRepository
from app.services.model_library import MODEL_SIDECAR_IMAGE_EXTENSIONS
from app.services.model_library_cache import clear_model_library_cache, get_model_library
from app.services.managed_downloads import managed_download_snapshot
from app.api.downloads import _operations, _download_payload
from pydantic import SecretStr

router = APIRouter(prefix="/api/civitai", tags=["model-library"])
from app.services.civitai_types import Kind, CATEGORIES


@router.get("/search")
def search(kind: Kind, q: str = "", field: Literal["name", "tag"] = "name",
           cursor: str | None = None, site: Site = "com"):
    try:
        return list_models(q, kind, field, cursor, site=site)
    except InvalidSearch as exc:
        raise HTTPException(422, detail="invalid_search") from exc
    except httpx.HTTPStatusError as exc:
        status = exc.response.status_code
        raise HTTPException(status if status in {401, 403, 404, 429} else 502, detail="catalog_unavailable") from exc
    except (httpx.RequestError, ValueError, KeyError, TypeError) as exc:
        raise HTTPException(502, detail="catalog_unavailable") from exc


class Candidates(BaseModel):
    kind: Kind
    files: dict[Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")], Annotated[int, Field(ge=0)] | None]


@router.post("/ownership")
def ownership(request: Candidates):
    config = AppConfig()
    fingerprints = index_for(config)
    return match_files(request.kind, configured_roots(config, request.kind), request.files, fingerprints)


class FileSelection(BaseModel):
    kind: Kind
    site: Site = "com"
    version_id: Annotated[int, Field(gt=0)]
    sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


class SupplementSelection(FileSelection):
    asset: str
    fields: set[Literal['description', 'words', 'preview']] = Field(
        default_factory=lambda: {'description', 'words', 'preview'}, min_length=1
    )


@router.post('/supplement')
def import_supplement(selection: SupplementSelection):
    config = AppConfig()
    root = resolve_model_root(data_dir=config.data_dir, fallback=config.model_dir)
    category = CATEGORIES[selection.kind]
    item = next((m for m in get_model_library(root, config=config).items if m.type==category and
                 m.stable_model_id==selection.asset), None)
    if item is None:
        raise HTTPException(404,detail='model_not_listed')
    try:
        version = _get(f'model-versions/{selection.version_id}', {}, site=selection.site)
        if version.get('id')!=selection.version_id:
            raise ValueError('model_file_changed')
        description=''
        if 'description' in selection.fields and not plain(version.get('description')) and isinstance(version.get('modelId'),int):
            description=_get(f"models/{version['modelId']}",{}, site=selection.site).get('description') or ''
        result=import_fields(config.data_dir,item,selection.sha256,version,description=description,fields=selection.fields)
    except (OSError, ValueError) as exc:
        raise HTTPException(409,detail='model_file_changed') from exc
    except httpx.HTTPError as exc:
        raise HTTPException(502,detail='catalog_unavailable') from exc
    clear_model_library_cache()
    return result


@router.post("/download")
def download(selection: FileSelection):
    config = AppConfig()
    root = resolve_model_root(data_dir=config.data_dir, fallback=config.model_dir)
    try:
        spec = select_download(root, selection.kind, selection.version_id, selection.sha256, site=selection.site)
    except FileExistsError as exc:
        raise HTTPException(409, detail="model_destination_exists") from exc
    except httpx.HTTPStatusError as exc:
        code = exc.response.status_code
        detail = download_denial_code() if code in {401, 403} else "catalog_unavailable"
        raise HTTPException(code if code in {401,403,404,429} else 502, detail=detail) from exc
    except (httpx.RequestError, KeyError, ValueError, TypeError) as exc:
        raise HTTPException(422, detail="model_file_changed") from exc
    op = _operations().enqueue(kind="managed.download", source_actor="local",
        request_snapshot={**managed_download_snapshot(spec), "civitai": True,
                          "civitai_detector_archive": selection.kind=="Detection" and spec.destination.suffix==".zip"},
        progress_total=spec.size_limit, progress_unit="bytes")
    return _download_payload(op.operation_id)


class AccessKey(BaseModel):
    key: SecretStr = Field(min_length=1, max_length=4096)


@router.get("/access")
def access():
    return {"configured": key_path().is_file()}


@router.put("/access")
def save_access(body: AccessKey):
    try:
        store_key(body.key.get_secret_value())
    except ValueError as exc:
        raise HTTPException(422, detail="invalid_key") from exc
    return access()


@router.delete("/access")
def forget_access():
    key_path().unlink(missing_ok=True)
    return access()


@router.get("/local-preview")
def external_preview(asset: str):
    config = AppConfig()
    root = resolve_model_root(data_dir=config.data_dir, fallback=config.model_dir)
    item = next((row for row in get_model_library(root).items
                 if row.type in CATEGORIES.values() and row.stable_model_id == asset), None)
    if item is None:
        raise HTTPException(404, detail="model_not_listed")
    def imported():
        image = saved_preview(config.data_dir,item)
        return Response(content=image,media_type='image/png') if image else Response(status_code=204)
    if item.source != 'external':
        return imported()
    try:
        registry = ExternalModelLibraryRepository(config.data_dir / "config/external-model-libraries.json")
        registered = next((p for p in registry.list() if p.enabled and p.root_id == item.root_id and p.path), None)
        model = item.path.resolve(strict=True)
        if not registered or not model.is_relative_to(Path(registered.path).resolve(strict=True)):
            return Response(status_code=204)
        for suffix in MODEL_SIDECAR_IMAGE_EXTENSIONS:
            preview = model.with_name(model.stem + suffix)
            if preview.is_file() and preview.resolve(strict=True).parent == model.parent:
                return FileResponse(preview)
        return imported()
    except OSError:
        pass
    return Response(status_code=204)
