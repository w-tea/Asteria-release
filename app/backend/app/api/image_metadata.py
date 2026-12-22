from __future__ import annotations

from base64 import b64encode
from io import BytesIO
from pathlib import Path

from fastapi import APIRouter, Header, HTTPException, Query, Request
from PIL import Image, ImageOps

from app.core.config import AppConfig
from app.schemas.image_metadata import (
    ImageMetadataLibraryPreviewRequest,
    ImageMetadataPickerCancelled,
    ImageMetadataPickerResult,
    ImageMetadataPickerSelected,
    ImageMetadataPickerUnavailable,
    ImageMetadataPreview,
    ImageMetadataUseAsInputRequest,
    ImageMetadataUseAsInputResponse,
)
from app.services import api_errors
from app.services.advanced_styles import AdvancedStylesError, AdvancedStylesRepository
from app.services.history import HistoryRepository
from app.services.image_metadata_import import build_image_metadata_preview
from app.services.image_metadata_receipts import ImageMetadataReceipt, ImageMetadataReceiptError, ImageMetadataReceiptStore
from app.services.model_library_cache import get_model_library
from app.services.model_profiles import ModelProfileRepository
from app.services.model_storage import resolve_model_root
from app.services.native_path_picker import pick_native_path


router = APIRouter(prefix="/api/image-metadata", tags=["image-metadata"])


def _receipt_store() -> ImageMetadataReceiptStore:
    return ImageMetadataReceiptStore(AppConfig().data_dir)


def _resource_context() -> tuple[object, set[str]]:
    config = AppConfig()
    model_root = resolve_model_root(data_dir=config.data_dir, fallback=config.model_dir)
    library = get_model_library(model_root)
    try:
        style_ids = {style.id for style in AdvancedStylesRepository(config.data_dir).list().styles}
    except AdvancedStylesError:
        style_ids = set()
    return library, style_ids


def _preview_thumbnail(staged_path: Path) -> str | None:
    """Return just the selected pixels, with no metadata or permanent copy."""
    try:
        with Image.open(staged_path) as source:
            source.thumbnail((400, 400))
            thumb = ImageOps.exif_transpose(source).convert("RGBA")
            thumb.info.clear()
            out = BytesIO()
            thumb.save(out, format="PNG")
            return b64encode(out.getvalue()).decode("ascii")
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        # A bad thumbnail should never make the settings unusable.
        return None


def _metadata_preview(
    receipt: ImageMetadataReceipt | None,
    *,
    history_payload: dict[str, object] | None = None,
    sidecar_path: Path | None = None,
) -> ImageMetadataPreview:
    library, style_ids = _resource_context()
    preview = build_image_metadata_preview(
        receipt.staged_path if receipt else None,
        preview_token=receipt.token if receipt else None,
        expires_at=receipt.expires_at if receipt else None,
        history_payload=history_payload,
        model_library=library,
        model_slot_types_by_profile={
            profile.id: {slot.id: slot.type for slot in profile.model_slots}
            for profile in ModelProfileRepository(AppConfig().model_profiles_path).list()
        },
        available_style_ids=style_ids,
        sidecar_path=sidecar_path,
        data_dir=AppConfig().data_dir,
    )
    if receipt and preview.source:
        preview.source.thumbnail_png = _preview_thumbnail(receipt.staged_path)
    return preview


def _raise_receipt_error(exc: ImageMetadataReceiptError) -> None:
    status_code = 409
    if exc.code in {
        api_errors.IMAGE_METADATA_IMAGE_UNSUPPORTED,
        api_errors.IMAGE_METADATA_IMAGE_INVALID,
    }:
        status_code = 400
    elif exc.code in {
        api_errors.IMAGE_METADATA_IMAGE_UNAVAILABLE,
        api_errors.IMAGE_METADATA_RECEIPT_NOT_FOUND,
    }:
        status_code = 404
    raise HTTPException(status_code=status_code, detail={"code": exc.code}) from exc


@router.post("/pick-and-preview", response_model=ImageMetadataPickerResult)
def pick_and_preview_image_metadata(x_asteria_lan: str | None = Header(default=None)) -> ImageMetadataPickerResult:
    if x_asteria_lan == '1':
        return ImageMetadataPickerUnavailable()
    status, selected = pick_native_path(
        target="file",
        title="Choose an image to reuse",
        initial_path=None,
        extensions=["png", "jpg", "jpeg", "webp"],
    )
    if status == "cancelled":
        return ImageMetadataPickerCancelled()
    if status != "selected" or not selected:
        return ImageMetadataPickerUnavailable()
    source = Path(selected)
    try:
        receipt = _receipt_store().stage_path(source)
        preview = _metadata_preview(receipt, sidecar_path=source.with_suffix(".asteria.json"))
    except ImageMetadataReceiptError as exc:
        _raise_receipt_error(exc)
    return ImageMetadataPickerSelected(preview=preview)


@router.post("/preview-upload", response_model=ImageMetadataPreview)
async def preview_uploaded_image_metadata(
    request: Request,
    filename: str = Query(min_length=1, max_length=260),
) -> ImageMetadataPreview:
    data = await request.body()
    try:
        receipt = _receipt_store().stage_bytes(data, filename=filename)
        return _metadata_preview(receipt)
    except ImageMetadataReceiptError as exc:
        _raise_receipt_error(exc)


@router.post("/preview-library", response_model=ImageMetadataPreview)
def preview_library_image_metadata(request: ImageMetadataLibraryPreviewRequest) -> ImageMetadataPreview:
    config = AppConfig()
    rows = HistoryRepository.get_many_existing(config.data_dir / "asteria.db", [request.generation_id])
    if not rows:
        raise HTTPException(
            status_code=404,
            detail={"code": api_errors.IMAGE_METADATA_LIBRARY_OUTPUT_NOT_FOUND},
        )
    item = rows[0]
    selected = Path(request.output_path)
    registered = [Path(value) for value in item["output_paths"] if isinstance(value, str) and value.strip()]
    unavailable = HTTPException(status_code=404, detail={"code": api_errors.IMAGE_METADATA_LIBRARY_OUTPUT_NOT_FOUND})
    try:
        requested = selected.resolve(strict=True)
    except (FileNotFoundError, NotADirectoryError):
        if selected in registered and item.get("media_kind") == "image":
            return _metadata_preview(None, history_payload=_settings_for_output(item, selected))
        raise unavailable from None
    except (OSError, RuntimeError, ValueError):
        raise unavailable from None
    if selected not in registered:
        match = next((value for value in registered if _same_existing_output(value, requested)), None)
        if match is None:
            raise unavailable
        selected = match
    if not requested.is_file():
        raise unavailable
    try:
        receipt = _receipt_store().stage_path(
            requested,
            generation_id=request.generation_id,
            output_path=str(requested),
        )
        return _metadata_preview(
            receipt,
            history_payload=_settings_for_output(item, selected),
            sidecar_path=requested.with_suffix(".asteria.json"),
        )
    except ImageMetadataReceiptError as exc:
        _raise_receipt_error(exc)


def _settings_for_output(item: dict, selected: Path) -> dict:
    outputs = item["settings"].get("primary_outputs")
    if isinstance(outputs, list):
        seeds = {row["seed"] for row in outputs if isinstance(row, dict)
                 and isinstance(row.get("path"), str) and Path(row["path"]) == selected
                 and type(row.get("seed")) is int and row["seed"] >= 0}
        if len(seeds) == 1:
            return {**item, "seed": next(iter(seeds))}
    return item


def _same_existing_output(registered: Path, requested: Path) -> bool:
    try:
        return registered.resolve(strict=True) == requested
    except (OSError, RuntimeError, ValueError):
        return False


@router.post("/use-as-input", response_model=ImageMetadataUseAsInputResponse)
def use_preview_image_as_input(request: ImageMetadataUseAsInputRequest) -> ImageMetadataUseAsInputResponse:
    try:
        asset = _receipt_store().consume_as_init_image(request.preview_token)
    except ImageMetadataReceiptError as exc:
        _raise_receipt_error(exc)
    return ImageMetadataUseAsInputResponse(path=str(asset.path), filename=asset.filename)
