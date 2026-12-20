from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException
from PIL import Image, ImageOps, PngImagePlugin
from pydantic import BaseModel, Field

from app.api.assets import _is_asteria_init_image_path, _is_registered_output_path
from app.core.config import AppConfig
from app.services.background_cutout import create_png
from app.services.color_mura import correct
from app.services.history import HistoryRepository
from app.services.user_settings import UserSettingsRepository, resolve_output_root


router = APIRouter(prefix="/api/image-edit/color-mura", tags=["image-edit"])


class Preview(BaseModel):
    path: str = Field(min_length=1)
    strength: Literal["weak", "medium", "strong"]
    mask_path: str | None = None


class Save(BaseModel):
    filename: str = Field(pattern=r"^[0-9a-f]{32}_color-mura-preview\.png$")


@router.post("/preview")
def preview(request: Preview):
    cfg = AppConfig()
    source = Path(request.path).resolve()
    if not (_is_asteria_init_image_path(source) or _is_registered_output_path(source)):
        raise HTTPException(403, detail={"code": "asset_source_image_not_registered"})
    if not source.is_file():
        raise HTTPException(404, detail={"code": "asset_source_image_not_found"})
    mask = None
    meta = {"strength": request.strength, "source": str(source)}
    if request.mask_path is not None:
        path = Path(request.mask_path).resolve()
        if path.parent != (cfg.data_dir / "mask_images").resolve():
            raise HTTPException(403, detail={"code": "asset_source_image_not_registered"})
        if not path.is_file():
            raise HTTPException(404, detail={"code": "asset_source_image_not_found"})
        mask_bytes = path.read_bytes()
        with Image.open(BytesIO(mask_bytes)) as opened:
            mask = opened.convert("L")
        meta.update(mask_path=str(path), mask_sha256=sha256(mask_bytes).hexdigest())
    data = source.read_bytes()
    with Image.open(BytesIO(data)) as opened:
        image = ImageOps.exif_transpose(opened)
        if mask is not None and mask.size != image.size:
            raise HTTPException(422, detail={"code": "color_mura_mask_size_mismatch"})
        result = correct(image, request.strength, mask)
        meta.update(source_sha256=sha256(data).hexdigest(), width=image.width, height=image.height)
        info = PngImagePlugin.PngInfo()
        info.add_text("asteria_color_mura", json.dumps(meta, ensure_ascii=False))
        output = BytesIO()
        result.save(output, format="PNG", pnginfo=info, icc_profile=image.info.get("icc_profile"))
    path = create_png(cfg.data_dir / "init_images", "color-mura-preview", output.getvalue())
    return {"filename": path.name}


@router.post("/save")
def save(request: Save):
    cfg = AppConfig()
    root = (cfg.data_dir / "init_images").resolve()
    preview_path = (root / request.filename).resolve()
    if preview_path.parent != root or not preview_path.is_file():
        raise HTTPException(404, detail={"code": "color_mura_preview_missing"})
    data = preview_path.read_bytes()
    with Image.open(BytesIO(data)) as image:
        if image.format != "PNG" or "asteria_color_mura" not in image.info:
            raise HTTPException(422, detail={"code": "color_mura_preview_invalid"})
        meta = json.loads(image.info["asteria_color_mura"])
    prefs = UserSettingsRepository(cfg.data_dir / "user-settings.json").load().output
    outputs = resolve_output_root(cfg.data_dir, prefs).resolve()
    history = HistoryRepository(cfg.data_dir / "asteria.db")
    path = create_png(outputs, "color-mura", data)
    try:
        entry = history.add(status="completed", profile="image_edit", prompt="", expanded_prompt="", negative_prompt="",
            settings={"image_edit_operation": "color_mura", "color_mura": meta, "width": meta["width"],
                      "height": meta["height"], "output_root": str(outputs)},
            model_slots={}, loras=[], embeddings=[], output_paths=[str(path)])
    except Exception:
        path.unlink(missing_ok=True)
        raise
    return {"filename": path.name, "history_id": entry}
