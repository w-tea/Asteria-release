from fastapi import APIRouter, HTTPException

from app.core.config import AppConfig
from app.services import api_errors
from app.services.presets import Preset, PresetKindMismatchError, PresetRepository

router = APIRouter(prefix="/api/presets", tags=["presets"])

ALLOWED_KINDS = {"hybrid_curve", "generation", "model_profile", "controlnet", "detailer", "topaz", "freeu", "sag", "apg", "rega", "ssg"}


def _repository() -> PresetRepository:
    return PresetRepository(AppConfig().data_dir / "presets.json")


@router.get("/{kind}")
def list_presets(kind: str, profile: str = "") -> dict:
    if kind not in ALLOWED_KINDS:
        raise HTTPException(status_code=404, detail={"code": api_errors.PRESET_KIND_NOT_FOUND})
    return {"items": _repository().list(kind, profile=profile)}


@router.post("/{kind}", response_model=Preset)
def save_preset(kind: str, preset: Preset) -> Preset:
    if kind not in ALLOWED_KINDS or preset.kind != kind:
        raise HTTPException(status_code=400, detail={"code": api_errors.INVALID_PRESET_KIND})
    try:
        if kind == "hybrid_curve":
            from app.schemas.hybrid import HybridSettings
            try:
                curve = HybridSettings(curve=preset.data).curve
            except ValueError as exc:
                raise HTTPException(status_code=422, detail="Invalid hybrid curve") from exc
            preset.data = curve.model_dump(mode="json")
        return _repository().save(preset)
    except PresetKindMismatchError as exc:
        raise HTTPException(status_code=400, detail={"code": api_errors.INVALID_PRESET_KIND}) from exc
    except OSError as exc:
        raise HTTPException(status_code=409, detail={"code": api_errors.PRESET_SAVE_FAILED}) from exc


@router.delete("/{kind}/{preset_id}")
def delete_preset(kind: str, preset_id: str) -> dict:
    if kind not in ALLOWED_KINDS:
        raise HTTPException(status_code=404, detail={"code": api_errors.PRESET_KIND_NOT_FOUND})
    try:
        deleted = _repository().delete(preset_id, kind=kind)
    except OSError as exc:
        raise HTTPException(status_code=409, detail={"code": api_errors.PRESET_SAVE_FAILED}) from exc
    return {"deleted": deleted}
