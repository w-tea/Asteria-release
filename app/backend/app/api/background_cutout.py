"""Image Edit actions. A preview is an ordinary reclaimable editor asset, not a result."""
from io import BytesIO
import json
from pathlib import Path

from fastapi import APIRouter, HTTPException
from PIL import Image
from pydantic import BaseModel, Field

from app.api.assets import _is_asteria_init_image_path, _is_registered_output_path
from app.api.models import get_repository
from app.core.config import AppConfig
from app.services import background_cutout as cutout
from app.services.history import HistoryRepository
from app.services.user_settings import UserSettingsRepository, resolve_output_root

router = APIRouter(prefix="/api/image-edit/background", tags=["image-edit"])


class Preview(BaseModel):
    path: str = Field(min_length=1)
    preserve_fine_edges: bool = False
    reduce_spill: bool = False


class Result(BaseModel):
    filename: str = Field(pattern=r"^[0-9a-f]{32}_ben3-preview\.png$")


def model_status():
    rows = get_repository().list_status({cutout.MODEL_ID})
    return rows[0] if rows else None


@router.get("/model")
def model():
    row = model_status()
    return {"ready": bool(row and row.status == "installed"),
            "status": row.status if row else "unavailable", "license_url": row.license_url if row else None}


@router.post("/preview")
def preview(request: Preview):
    source = Path(request.path).resolve()
    if not (_is_asteria_init_image_path(source) or _is_registered_output_path(source)):
        raise HTTPException(403, detail={"code": "asset_source_image_not_registered"})
    if not source.is_file():
        raise HTTPException(404, detail={"code": "asset_source_image_not_found"})
    row = model_status()
    if not row or row.status != "installed":
        raise HTTPException(409, detail={"code": "background_model_not_ready"})
    assets = AppConfig().data_dir / "init_images"
    try:
        data = cutout.prepare(source, row.path, line=request.preserve_fine_edges, color=request.reduce_spill,
                              model_digest=row.checksum_sha256, assets=assets)
    except ImportError as exc:
        raise HTTPException(503, detail={"code": "background_runtime_missing"}) from exc
    path = cutout.create_png(assets, "ben3-preview", data)
    return {"filename": path.name}


def read_result(result: Result, config: AppConfig):
    root = (config.data_dir / "init_images").resolve()
    path = (root / result.filename).resolve()
    if path.parent != root or not path.is_file():
        raise HTTPException(404, detail={"code": "background_preview_missing"})
    data = path.read_bytes()
    with Image.open(BytesIO(data)) as img:
        if img.format != "PNG" or img.mode != "RGBA" or "asteria_background_cutout" not in img.info:
            raise HTTPException(422, detail={"code": "background_preview_invalid"})
        return data, json.loads(img.info["asteria_background_cutout"]), img.getchannel("A")


@router.post("/save")
def save(result: Result):
    config = AppConfig()
    prefs = UserSettingsRepository(config.data_dir / "user-settings.json").load().output
    root = resolve_output_root(config.data_dir, prefs).resolve()
    data, metadata, _ = read_result(result, config)
    repository = HistoryRepository(config.data_dir / "asteria.db")
    path = cutout.create_png(root, "cutout", data)
    try:
        item = repository.add(status="completed", profile="image_edit", prompt="", expanded_prompt="",
                              negative_prompt="", settings={"image_edit_operation": "background_cutout",
                              "background_cutout": metadata, "width": metadata["width"], "height": metadata["height"],
                              "output_root": str(root)}, model_slots={}, loras=[], embeddings=[], output_paths=[str(path)])
    except Exception:
        path.unlink(missing_ok=True)
        raise
    return {"filename": path.name, "path": str(path), "history_id": item}


@router.post("/mask")
def mask(result: Result):
    config = AppConfig()
    _, _, alpha = read_result(result, config)
    buf = BytesIO()
    alpha.save(buf, "PNG")
    path = cutout.create_png(config.data_dir / "mask_images", "foreground-mask", buf.getvalue())
    return {"path": str(path)}
