from typing import Annotated, Literal

from fastapi import APIRouter, HTTPException, Query
import httpx
from pydantic import BaseModel, Field

from app.api.civitai import AccessKey
from app.api.downloads import _download_payload, _operations
from app.core.config import AppConfig
from app.services import huggingface_catalog as hub
from app.services.civitai_types import Kind
from app.services.managed_downloads import managed_download_snapshot
from app.services.model_storage import resolve_model_root

router=APIRouter(prefix="/api/huggingface",tags=["model-library"])


def remote_error(exc):
    if isinstance(exc,httpx.HTTPStatusError):
        code=exc.response.status_code
        if code in {401,403}: return HTTPException(code,detail="huggingface_access_required")
        if code in {404,429}: return HTTPException(code,detail="catalog_unavailable")
    if isinstance(exc,ValueError): return HTTPException(422,detail="invalid_model_file")
    return HTTPException(502,detail="catalog_unavailable")


@router.get("/search")
def search(q: Annotated[str,Query(max_length=2048)]="",field:Literal["name","tag"]="name",
           cursor: Annotated[str|None,Query(max_length=4096)]=None):
    try: return hub.search(q,field,cursor)
    except (httpx.HTTPError,ValueError,KeyError) as exc: raise remote_error(exc) from exc


class Selection(BaseModel):
    kind: Kind
    repo: str
    revision: Annotated[str,Field(pattern=r"^[a-f0-9]{40}$")]
    name: str
    sha256: Annotated[str,Field(pattern=r"^[a-f0-9]{64}$")]


@router.post("/download")
def download(selection:Selection):
    config=AppConfig()
    root=resolve_model_root(data_dir=config.data_dir,fallback=config.model_dir)
    try: spec=hub.download_spec(root,selection.kind,selection.repo,selection.revision,selection.name,selection.sha256)
    except FileExistsError as exc: raise HTTPException(409,detail="model_destination_exists") from exc
    except (httpx.HTTPError,ValueError,KeyError) as exc: raise remote_error(exc) from exc
    op=_operations().enqueue(kind="managed.download",source_actor="local",
        request_snapshot={**managed_download_snapshot(spec),"huggingface":True},progress_total=spec.expected_size,progress_unit="bytes")
    return _download_payload(op.operation_id)


@router.get("/access")
def access():
    return {"configured":hub.key_path().is_file()}


@router.put("/access")
def set_token(body:AccessKey):
    try: hub.store_token(body.key.get_secret_value())
    except ValueError as exc: raise HTTPException(422,detail="invalid_key") from exc
    return access()


@router.delete("/access")
def remove_token():
    hub.key_path().unlink(missing_ok=True)
    return access()
