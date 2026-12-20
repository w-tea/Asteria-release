from contextlib import contextmanager
from datetime import UTC, datetime
from hashlib import sha256
import csv
from io import StringIO
import json
import re
import shutil
import sqlite3
from tempfile import TemporaryDirectory
from typing import Any
from pathlib import Path
from uuid import uuid4

from fastapi import APIRouter, HTTPException, Response
import numpy as np
from PIL import Image
from safetensors import safe_open

from app.core.config import AppConfig
from app.api.generation import _data_dir, _generate, _output_dir_for, _record_xyz_history
from app.services.artifact_lifecycle import artifact_write_operation
from app.services.history import HistoryRepository
from app.services.comfy_admission import (
    ComfyAdmissionError,
    ComfyAdmissionTimeoutError,
    ComfyCleanupPendingError,
    acknowledge_comfy_cleanup,
    comfy_admission,
)
from app.services.runtime_process import RuntimeProcessManager
from app.services.merge_sidecar_history import is_previous_sidecar, recorded_output_matches
from app.services.merge_comparison import check_model, describe_pair, existing_render, replay_request
from app.services.merge_recipes import (
    BLOCK_SCHEMAS,
    CALCULATION_MODES,
    CALCULATION_MODE_COMPATIBILITY,
    MERGE_MODES,
    SINGLE_ADJUST_FIELDS,
    validate_single_adjust,
    MERGE_TYPES,
    MergeAnalysis,
    MergeExecutionError,
    MergeRecipe,
    MergeRecipeRepository,
    MergeRun,
    MergeRunRepository,
    MergeSource,
    analyze_merge_recipe,
    execute_merge_recipe,
    expand_dice_recipe,
    preflight_anima_merge_architecture,
    preflight_anima_merge_recipe,
    resolve_merge_source_fingerprints,
    unique_merge_output_path,
    _publish_merge_output,
)
from app.services.merge_runtime_contract import (
    MERGE_RUNTIME_CONTRACT_VERSION,
    MergeRuntimeContractError,
    normalize_merge_runtime_recipe,
    restore_merge_runtime_recipe,
)
from app.services.merge_xyz import (
    MergeXYZPlan,
    MergeXYZSourceIdentity,
    MergeXYZValidationError,
    estimate_merge_xyz_resources,
    iter_merge_xyz_candidates,
    normalize_merge_xyz_axes,
    resolve_merge_xyz_sources,
)
from app.services.merge_presets import (
    MergeBlockPreset,
    MergePresetRepository,
    canonical_merge_schema,
    expand_sdxl_native_weights,
    merge_schema_family,
    migrate_legacy_flux2_weight_text,
    migrate_legacy_flux2_weights,
    user_preset_id,
)
from app.services.model_dependencies import ModelDependencyRepository, ModelDependencyStatus
from app.services.model_fingerprints import ModelFingerprintService
from app.services.model_storage import resolve_model_root
from app.services.operation_coordinator import OperationCoordinator
from app.services.operation_executor import (
    OperationExecutionContext,
    OperationExecutionError,
    OperationExecutionResult,
)
from app.services.merge_calculation_modes import (
    ASTERIA_CALCULATION_MODES,
    CALCULATION_CONTRACT_VERSION,
    CALCULATION_IMPLEMENTATION_REVISION,
    CALCULATION_PARAMETER_SCHEMA_VERSION,
    calculation_mode_contract,
    normalize_calculation_parameters,
)
from app.services.disk_reservation import DiskReservationError, disk_reservations
from app.services.operation_repository import OperationRepository
from app.services.schema_versions import CURRENT_SCHEMA_VERSIONS
from app.services.metadata import MetadataWriter
from app.services.xyz_grid import XYZContactSheetStager, XYZGridAxis, XYZGridCell
from app.services.user_settings import UserSettingsRepository, resolve_merge_preset_dir
from app.schemas.generation import Txt2ImgRequest, XYZAxis, XYZCellResult, XYZPlotResponse, resolve_xyz_hybrid
from app.services.runtime import ComfyClient, RuntimeErrorResponse
from pydantic import BaseModel, Field

router = APIRouter(prefix="/api/merge", tags=["merge"])


MERGE_XYZ_AXIS_TARGETS = (
    *(f"adjust_{field}" for field in SINGLE_ADJUST_FIELDS),
    "alpha",
    "beta",
    "alpha_beta",
    "seed",
    "sampler",
    "scheduler",
    "hybrid_curve",
    "checkpoint",
    "model_A",
    "model_B",
    "model_C",
    "merge_mode",
    "calculation_mode",
    "mbw_preset",
    "mbw_alpha",
    "mbw_beta",
    "pinpoint_blocks",
    "pinpoint_adjust",
    "pinpoint_element",
    "pinpoint_element_ext",
    "effective",
    "prompt",
    "elemental",
    "dice",
)
MERGE_XYZ_CANONICAL_TARGETS = {target.lower() for target in MERGE_XYZ_AXIS_TARGETS}
_merge_operation_coordinators: dict[Path, OperationCoordinator] = {}
_merge_operation_results: dict[str, MergeRun] = {}
_merge_operation_errors: dict[str, HTTPException] = {}


class MergeRecipeOperationExecutor:
    version = "merge-recipe-v1.1"

    def resource_claims(self, _snapshot: dict) -> tuple[str, ...]:
        recipe = _snapshot.get("recipe")
        if isinstance(recipe, dict) and recipe.get("save_model"):
            return ("disk_write_heavy",)
        return ("cpu_heavy",)

    def execute(self, context: OperationExecutionContext) -> OperationExecutionResult:
        recipe = MergeRecipe.model_validate(context.request_snapshot["recipe"])
        config = AppConfig()
        output_root = resolve_model_root(data_dir=config.data_dir, fallback=config.model_dir)
        source_sizes: list[int] = []
        for source in recipe.sources:
            try:
                source_sizes.append(Path(source.path).stat().st_size)
            except OSError:
                continue
        try:
            with disk_reservations.reserve(
                output_root,
                max(source_sizes, default=64 * 1024 * 1024),
                owner_id=context.operation.operation_id,
            ):
                run = execute_merge_recipe(
                    recipe,
                    output_root,
                    transient=not recipe.save_model,
                    fingerprint_service=ModelFingerprintService(
                        config.data_dir / "config" / "model-fingerprints.json"
                    ),
                )
            run.operation_id = context.operation.operation_id
            recipe.source_fingerprints = [
                dict(item) for item in run.source_fingerprints
            ]
        except DiskReservationError as exc:
            raise OperationExecutionError("disk_space_insufficient", retryable=True) from exc
        except MergeExecutionError as exc:
            error = HTTPException(status_code=400, detail=str(exc))
            _merge_operation_errors[context.operation.operation_id] = error
            raise OperationExecutionError("merge_execution_failed", retryable=True) from exc
        if recipe.save_model:
            recipe.output_path = run.output_path
        if context.request_snapshot.get("persist_recipe", True):
            try:
                _repository().save(recipe)
            except OSError as exc:
                error = HTTPException(status_code=409, detail=f"Could not save merge recipe: {exc}")
                _merge_operation_errors[context.operation.operation_id] = error
                raise OperationExecutionError("merge_result_persistence_failed", retryable=True) from exc
        try:
            _run_repository().save(run)
        except OSError as exc:
            error = HTTPException(status_code=409, detail=f"Could not save merge run history: {exc}")
            _merge_operation_errors[context.operation.operation_id] = error
            raise OperationExecutionError("merge_result_persistence_failed", retryable=True) from exc
        _merge_operation_results[context.operation.operation_id] = run
        return OperationExecutionResult(artifact_refs=(f"merge-run:{run.id}",))


def _merge_operation_coordinator() -> OperationCoordinator:
    db_path = (AppConfig().data_dir / "asteria.db").absolute()
    coordinator = _merge_operation_coordinators.get(db_path)
    if coordinator is None:
        coordinator = OperationCoordinator(OperationRepository(db_path), auto_start=False)
        coordinator.register_executor("merge.recipe", MergeRecipeOperationExecutor())
        _merge_operation_coordinators[db_path] = coordinator
    return coordinator


def configure_merge_operation_coordinator(coordinator: OperationCoordinator) -> None:
    coordinator.register_executor("merge.recipe", MergeRecipeOperationExecutor())
    _merge_operation_coordinators[coordinator.repository.db_path.absolute()] = coordinator


class MergeXYZAxis(XYZAxis):
    target: str
    values: list[str] = Field(default_factory=list)
    label: str = ""


class MergeXYZPrecheckRequest(BaseModel):
    render_duplicates: bool = False
    recipe: MergeRecipe
    base: Txt2ImgRequest
    axes: list[MergeXYZAxis]
    contact_sheet: bool = True
    confirmation_fingerprint: str = ""


class MergeXYZEstimateResponse(BaseModel):
    representatives: list[int]
    render_count: int
    candidate_count: int
    axis_counts: list[int]
    order: str
    final_width: int
    final_height: int
    raw_rgb_staging_bytes: int
    temporary_bytes_lower_bound: int
    temporary_bytes_upper_bound: int
    source_size_lower_bound_bytes: int
    duration_seconds: float | None
    duration_label: str
    png_representable: bool
    warning_severity: str
    requires_confirmation: bool
    confirmation_fingerprint: str


class MergeBlockPresetRequest(BaseModel):
    name: str
    family: str
    weights: list[float]
    description: str = ""


class MergeBlockPresetBundle(BaseModel):
    schema_: str = Field(default="asteria.merge.block-presets.v1", alias="schema")
    items: list[MergeBlockPreset]


class MergeBlockPresetImportRequest(MergeBlockPresetBundle):
    overwrite: bool = False


class MergeBlockPresetImportResponse(BaseModel):
    imported: int
    skipped: list[str]
    items: list[MergeBlockPreset]


class PromotePrecheckCandidateRequest(BaseModel):
    candidate_path: str = ""
    metadata_path: str = ""
    output_name: str = ""
    generation_id: int | None = Field(default=None, gt=0)
    candidate_id: str = ""


class PromotePrecheckCandidateResponse(BaseModel):
    output_path: str
    metadata_path: str
    promoted_from: str


class ClearMergeCandidateCacheResponse(BaseModel):
    deleted_files: int
    deleted_roots: list[str]
    failed_roots: list[str] = []


class MergeDiceChallengeRequest(BaseModel):
    recipe: MergeRecipe
    count: int = 1
    start_seed: int | None = None
    include_elemental_report: bool = True


class MergeDiceChallengeItem(BaseModel):
    index: int
    dice_seed: int
    merge_recipe_patch: dict[str, Any]
    elemental_matches: list[dict[str, Any]] = []


class MergeDiceChallengeResponse(BaseModel):
    report_path: str
    items: list[MergeDiceChallengeItem]


class MergeMetadataAudit(BaseModel):
    output_exists: bool
    metadata_exists: bool
    recipe_present: bool
    safetensors_metadata_present: bool
    safetensors_recipe_present: bool
    recipe_matches_safetensors: bool | None = None
    missing_reproducibility_fields: list[str] = []
    warnings: list[str] = []


class MergeMetadataReadResponse(BaseModel):
    metadata_path: str
    output_path: str
    schema_: str = Field(default="", alias="schema")
    transient: bool | None = None
    recipe: dict[str, Any] = {}
    logs: list[str] = []
    payload: dict[str, Any] = {}
    safetensors_metadata: dict[str, str] = {}
    audit: MergeMetadataAudit


def _repository() -> MergeRecipeRepository:
    return MergeRecipeRepository(AppConfig().data_dir / "merge-recipes.json")


def _run_repository() -> MergeRunRepository:
    data_dir = AppConfig().data_dir
    return MergeRunRepository(data_dir / "reports" / "merge-runs.json", legacy_path=data_dir / "merge-runs.json")


def _preset_repository(config: AppConfig | None = None) -> MergePresetRepository:
    config = config or AppConfig()
    settings = UserSettingsRepository(config.data_dir / "user-settings.json").load()
    preset_dir = resolve_merge_preset_dir(config.data_dir, settings.storage, config.merge_preset_dir)
    return MergePresetRepository(config.data_dir, preset_dir=preset_dir)


def _model_root(config: AppConfig) -> Path:
    return resolve_model_root(data_dir=config.data_dir, fallback=config.model_dir)


def _dependency_repository(config: AppConfig) -> ModelDependencyRepository:
    return ModelDependencyRepository(
        manifest_path=config.model_dependencies_path,
        model_root=_model_root(config),
    )


def _dependency_status_item(status: ModelDependencyStatus, model_root: Path) -> dict[str, Any]:
    try:
        relative_path = status.path.relative_to(model_root).as_posix()
    except ValueError:
        relative_path = status.path.as_posix()
    return {
        "id": status.id,
        "label": status.label,
        "type": status.type,
        "status": status.status,
        "relative_path": relative_path,
        "slot_id": status.slot_id,
        "source_url": status.source_url,
    }


def _dependency_status_items(config: AppConfig, profile: str, *, missing_only: bool = False) -> list[dict[str, Any]]:
    model_root = _model_root(config)
    return [
        _dependency_status_item(status, model_root)
        for status in _dependency_repository(config).list_status(profile=profile)
        if not missing_only or status.status != "installed"
    ]


def _block_schema_label(schema_id: str) -> str:
    return {
        "sd15_sd2": "SD1/SD2",
        "sdxl": "SDXL",
        "anima": "Anima",
        "anima_2_9b_40": "Anima 2.9B (40 blocks)",
        "anima_3_8b_52": "Anima 3.8B (52 blocks)",
        "flux1": "Flux.1",
        "flux2": "Flux.2",
    }.get(schema_id, schema_id)


def _safe_model_name(value: str, fallback: str) -> str:
    name = "".join(ch if ch.isalnum() or ch in {"-", "_", "."} else "_" for ch in value.strip())
    return name or fallback


def _unique_path(path: Path) -> Path:
    try:
        exists = path.exists()
    except OSError:
        exists = True
    if not exists:
        return path
    return path.with_name(f"{path.stem}_{uuid4().hex[:8]}{path.suffix}")


def _path_exists(path: Path) -> bool:
    return _path_exists_or_none(path) is True


def _path_exists_or_none(path: Path) -> bool | None:
    try:
        return path.exists()
    except OSError:
        return None


def _path_is_file(path: Path) -> bool:
    try:
        return path.is_file()
    except OSError:
        return False


def _resolve_or_self(path: Path) -> Path:
    try:
        return path.resolve()
    except OSError:
        return path


def _metadata_root(path: Path) -> Path:
    return _resolve_or_self(path)


def _allowed_metadata_roots(config: AppConfig) -> list[Path]:
    model_root = resolve_model_root(data_dir=config.data_dir, fallback=config.model_dir)
    return [_metadata_root(config.data_dir), _metadata_root(config.model_dir), _metadata_root(model_root)]


def _is_under_any(path: Path, roots: list[Path]) -> bool:
    return any(path == root or root in path.parents for root in roots)


def _output_path_from_metadata_path(metadata_path: Path, payload: dict[str, Any]) -> Path:
    output_path = payload.get("output_path")
    if isinstance(output_path, str) and output_path.strip():
        return Path(output_path).resolve()
    name = metadata_path.name
    if name.endswith(".asteria.merge.json"):
        return (metadata_path.parent / name.removesuffix(".asteria.merge.json")).with_suffix(".safetensors").resolve()
    return metadata_path.with_suffix(".safetensors").resolve()


REPRODUCIBLE_RECIPE_FIELDS = [
    "merge_type",
    "model_family",
    "merge_mode",
    "calc_mode",
    "block_schema",
    "sources",
    "alpha",
    "beta",
    "block_weights",
    "block_weights_alpha",
    "block_weights_beta",
    "block_weight_preset",
    "include_blocks",
    "exclude_blocks",
    "pinpoint_blocks",
    "pinpoint_elements",
    "pinpoint_adjust",
    "elemental_rules",
    "adjust_values",
    "calculation_option",
    "calculation_contract_version",
    "calculation_parameter_schema_version",
    "calculation_parameters",
    "calculation_implementation_revision",
    "source_fingerprints",
    "dice_mode",
    "dice_seed",
    "dice_ranges",
    "lora_metadata_mode",
    "lora_same_to_strength",
    "prompt_ratio_source",
    "use_cuda",
    "fp16",
    "save_metadata",
    "copy_config",
    "prune",
    "reset_clip_ids",
    "use_old_calc_method",
    "debug",
    "bake_in_vae",
    "lora_rank",
    "lora_conv_rank",
    "lora_source_ratio",
    "checkpoint_lora_strength",
    "output_name",
]


def _read_safetensors_metadata(output_path: Path) -> dict[str, str]:
    if not _path_exists(output_path) or output_path.suffix.lower() != ".safetensors":
        return {}
    try:
        with safe_open(output_path, framework="pt", device="cpu") as handle:
            return dict(handle.metadata() or {})
    except Exception:
        return {}


def _merge_metadata_audit(payload: dict[str, Any], output_path: Path, safetensors_metadata: dict[str, str],
                          *, previous_output_unavailable: bool = False) -> MergeMetadataAudit:
    recipe = payload.get("recipe")
    recipe_dict = recipe if isinstance(recipe, dict) else {}
    safetensors_recipe: dict[str, Any] | None = None
    safetensors_recipe_raw = safetensors_metadata.get("asteria.merge.recipe")
    if safetensors_recipe_raw:
        try:
            parsed = json.loads(safetensors_recipe_raw)
            if isinstance(parsed, dict):
                safetensors_recipe = parsed
        except json.JSONDecodeError:
            safetensors_recipe = None
    warnings: list[str] = []
    if recipe_dict and not safetensors_recipe:
        warnings.append("safetensors_recipe_metadata_missing")
    output_exists_state = False if previous_output_unavailable else _path_exists_or_none(output_path)
    output_exists = output_exists_state is True
    if output_exists_state is not False and not safetensors_metadata:
        warnings.append("safetensors_metadata_missing_or_unreadable")
    missing_fields = [field for field in REPRODUCIBLE_RECIPE_FIELDS if field not in recipe_dict]
    comparison_recipe = recipe_dict
    if safetensors_recipe is not None and "output_content_hash" not in safetensors_recipe:
        # The final file hash is added to the sidecar after the embedded recipe is written.
        comparison_recipe = {key: value for key, value in recipe_dict.items() if key != "output_content_hash"}
    return MergeMetadataAudit(
        output_exists=output_exists,
        metadata_exists=True,
        recipe_present=bool(recipe_dict),
        safetensors_metadata_present=bool(safetensors_metadata),
        safetensors_recipe_present=safetensors_recipe is not None,
        recipe_matches_safetensors=(comparison_recipe == safetensors_recipe) if recipe_dict and safetensors_recipe is not None else None,
        missing_reproducibility_fields=missing_fields,
        warnings=warnings,
    )


def _candidate_roots(config: AppConfig) -> dict[str, list[Path]]:
    model_root = resolve_model_root(data_dir=config.data_dir, fallback=config.model_dir)
    return {
        "checkpoints": [
            _resolve_or_self(config.model_dir / "checkpoints" / "merge-candidates" / "checkpoints"),
            _resolve_or_self(model_root / "merge-candidates" / "checkpoints"),
        ],
        "lora": [
            _resolve_or_self(model_root / "merge-candidates" / "lora"),
        ],
    }


@router.get("/metadata", response_model=MergeMetadataReadResponse)
def read_merge_metadata(path: str) -> MergeMetadataReadResponse:
    config = AppConfig()
    try:
        requested_path = Path(path).resolve()
    except OSError as exc:
        raise HTTPException(status_code=404, detail="merge_metadata_not_found") from exc
    allowed_roots = _allowed_metadata_roots(config)
    if not _is_under_any(requested_path, allowed_roots):
        raise HTTPException(status_code=400, detail="merge_metadata_path_outside_allowed_roots")

    metadata_path = requested_path
    payload: dict[str, Any] = {}
    if requested_path.suffix.lower() == ".safetensors":
        metadata_path = requested_path.with_suffix(".asteria.merge.json")
        output_path = requested_path
    else:
        output_path = requested_path
    try:
        metadata_available = metadata_path.exists() and metadata_path.is_file()
    except OSError:
        metadata_available = False
    if metadata_available:
        try:
            loaded = json.loads(metadata_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                payload = loaded
        except (OSError, json.JSONDecodeError) as exc:
            raise HTTPException(status_code=400, detail="merge_metadata_unreadable") from exc
    else:
        raise HTTPException(status_code=404, detail="merge_metadata_not_found")

    if requested_path.suffix.lower() != ".safetensors":
        try:
            output_path = _output_path_from_metadata_path(metadata_path, payload)
        except OSError as exc:
            raise HTTPException(status_code=400, detail="merge_metadata_unreadable") from exc
    if not _is_under_any(output_path, allowed_roots):
        raise HTTPException(status_code=400, detail="merge_output_path_outside_allowed_roots")

    safetensors_metadata = _read_safetensors_metadata(output_path)
    archived = is_previous_sidecar(metadata_path, output_path)
    previous_output_unavailable = False
    if archived or (requested_path == output_path and not safetensors_metadata.get('asteria.merge.recipe')):
        try:
            matches = recorded_output_matches(payload, output_path, output_path)
        except OSError:
            matches = None
        if archived and matches is not True:
            previous_output_unavailable = True
            safetensors_metadata = {}
        elif not archived and matches is False:
            raise HTTPException(status_code=404, detail="merge_metadata_not_found")
    recipe = payload.get("recipe") if isinstance(payload.get("recipe"), dict) else {}
    logs = payload.get("logs") if isinstance(payload.get("logs"), list) else []
    return MergeMetadataReadResponse(
        **{
            "metadata_path": str(metadata_path),
            "output_path": str(output_path),
            "schema": str(payload.get("schema", "")),
            "transient": payload.get("transient") if isinstance(payload.get("transient"), bool) else None,
            "recipe": recipe,
            "logs": [str(item) for item in logs],
            "payload": payload,
            "safetensors_metadata": safetensors_metadata,
            "audit": _merge_metadata_audit(payload, output_path, safetensors_metadata,
                                          previous_output_unavailable=previous_output_unavailable),
        }
    )


@router.get("/recipes")
def list_merge_recipes() -> dict[str, list[MergeRecipe]]:
    return {"items": _repository().list()}


@router.get("/runs")
def list_merge_runs() -> dict[str, list[MergeRun]]:
    return {"items": _run_repository().list()}


@router.post("/layer-comparison")
def compare_merge_layers(recipe: MergeRecipe, previous_id: str = "", saved_id: str = "") -> dict:
    from app.services.merge_layer_ranges import layer_report

    return layer_report(
        recipe, _run_repository().list(),
        ModelFingerprintService(AppConfig().data_dir / "config" / "model-fingerprints.json"),
        previous_id=previous_id, saved_id=saved_id,
    )


@router.get("/catalog")
def merge_catalog(model_family: str | None = None) -> dict:
    config = AppConfig()
    public_block_schemas = {
        key: value
        for key, value in BLOCK_SCHEMAS.items()
        if key != "flux"
    }
    check_flux2 = model_family in {None, "flux2"}
    flux2_missing_dependencies = _dependency_status_items(config, "flux2", missing_only=True) if check_flux2 else []
    if not check_flux2:
        flux2_status = "schema_pending"
        flux2_note = "Flux.2 model files are checked when Flux.2 is selected."
    elif flux2_missing_dependencies:
        flux2_status = "blocked_by_local_assets"
        flux2_note = "Flux.2 fixed-seed image verification is blocked until matching local text encoder and VAE assets are placed."
    else:
        flux2_status = "schema_verified"
        flux2_note = "Flux.2 local text encoder and VAE assets are present; fixed-seed image verification is still pending."
    return {
        "merge_types": [
            {"id": "checkpoint", "label": "Checkpoint merge"},
            {"id": "lora", "label": "LoRA merge"},
            {"id": "lora_to_checkpoint", "label": "LoRA into checkpoint"},
            {"id": "extract_lora", "label": "Extract LoRA"},
        ],
        "merge_modes": [{"id": key, **value} for key, value in MERGE_MODES.items()],
        "calculation_modes": [
            (
                calculation_mode_contract(key)
                if key in ASTERIA_CALCULATION_MODES
                else {"id": key, "label": key, "description": value, "parameters": {}}
            )
            for key, value in CALCULATION_MODES.items()
        ],
        "calculation_mode_compatibility": CALCULATION_MODE_COMPATIBILITY,
        "block_schemas": [{"id": key, "label": _block_schema_label(key), "blocks": value} for key, value in public_block_schemas.items()],
        "block_filter_help": {
            "special_tokens": ["Adjust", "VAE", "print"],
            "substring_examples": ["attn", "mlp", "conv", "norm"],
            "syntax_examples": ["IN00", "OUT00", "IN00-IN04", "NOT OUT00", "attn"],
            "elemental_alias_examples": ["TIME", "LABEL", "CLIPL", "CLIPG", "OUT9", "VAE", "IN410", "NOT attn"],
            "family_examples": {
                "sd15_sd2": ["BASE", "IN00", "MID", "OUT11"],
                "sdxl": ["BASE", "IN00", "M00", "OUT16"],
                "anima": ["BASE", "B000", "LLM000", "OUT"],
                "flux1": ["CLIP", "T5", "IN", "D000", "S000", "OUT"],
                "flux2": ["CLIP", "T5", "IN", "D000", "S000", "OUT"],
            },
        },
        "model_family_capabilities": [
            {
                "id": "sd15_sd2",
                "supports_supermerger_adjust": True,
                "adjust_note": "SuperMerger FINETUNES keys are expected on SD1/SD2-style checkpoints.",
                "verification_status": "schema_verified",
                "verification_note": "SD1/SD2 schema and preset projection are available; current real-image parity focus is SDXL and Anima.",
                "missing_dependencies": [],
            },
            {
                "id": "sdxl",
                "supports_supermerger_adjust": True,
                "adjust_note": "SuperMerger FINETUNES keys were verified on SDXL checkpoints.",
                "verification_status": "image_verified",
                "verification_note": "SDXL merge, LoRA, pre-check XYZ, promoted checkpoints, and R-ESGAN4x comparison images have current artifact evidence.",
                "missing_dependencies": [],
            },
            {
                "id": "anima",
                "supports_supermerger_adjust": False,
                "adjust_note": "Anima checkpoints do not expose the SuperMerger FINETUNES keys used by Adjust.",
                "verification_status": "image_verified",
                "verification_note": "Anima MBW candidate images and promoted checkpoint generation have current artifact evidence.",
                "missing_dependencies": [],
            },
            {
                "id": "flux1",
                "supports_supermerger_adjust": False,
                "adjust_note": "Flux.1 checkpoints do not expose the SuperMerger FINETUNES keys used by Adjust.",
                "verification_status": "schema_verified",
                "verification_note": "Flux.1 block mapping and runtime path are wired; broader two-source image comparison depends on compatible local model coverage.",
                "missing_dependencies": [],
            },
            {
                "id": "flux2",
                "supports_supermerger_adjust": False,
                "adjust_note": "Flux.2 checkpoints use the Flux-style block schema but require a separate generation workflow.",
                "verification_status": flux2_status,
                "verification_note": flux2_note,
                "missing_dependencies": flux2_missing_dependencies,
            },
        ],
        "block_presets": [
            preset.model_dump()
            for preset in _preset_repository(config).list()
            if preset.family != "flux"
        ],
        "elemental_targets": ["*", "CLIP", "T5", "BASE", "IN", "MID", "M00", "OUT", "D", "S"],
        "adjust_parameters": [
            {"id": "detail_noise_1", "label": "Detail / noise 1"},
            {"id": "detail_noise_2", "label": "Detail / noise 2"},
            {"id": "detail_noise_3", "label": "Detail / noise 3"},
            {"id": "contrast_detail", "label": "Contrast / detail"},
            {"id": "brightness", "label": "Brightness"},
            {"id": "color_tone_1", "label": "Color tone 1"},
            {"id": "color_tone_2", "label": "Color tone 2"},
            {"id": "color_tone_3", "label": "Color tone 3"},
        ],
        "dice_modes": ["R", "U", "X", "ER", "EU", "EX", "Custom"],
        "dice_range_parameters": [
            {"id": "alpha", "label": "Alpha range", "placeholder": "0.1,0.9", "help": "Bounds for global alpha Dice randomization."},
            {"id": "beta", "label": "Beta range", "placeholder": "0,0.4", "help": "Bounds for global beta Dice randomization when the merge mode uses beta."},
            {"id": "lower", "label": "Token lower", "placeholder": "0.2 or 0.2,0.2,...", "help": "Per-block lower values for X/D and EX token expansion."},
            {"id": "upper", "label": "Token upper", "placeholder": "0.6 or 0.6,0.6,...", "help": "Per-block upper values for X/D and EX token expansion."},
            {"id": "lower_delta", "label": "Clamp lower", "placeholder": "0 or 0,0,...", "help": "Per-block minimum clamp for R/U/X/D token expansion."},
            {"id": "upper_delta", "label": "Clamp upper", "placeholder": "1 or 1,1,...", "help": "Per-block maximum clamp for R/U/X/D token expansion."},
            {"id": "round", "label": "Round", "placeholder": "3", "help": "Decimal places for expanded block and Elemental random ratios."},
        ],
        "xyz_axis_targets": list(MERGE_XYZ_AXIS_TARGETS),
    }


@router.post("/block-presets", response_model=MergeBlockPreset)
def save_merge_block_preset(request: MergeBlockPresetRequest) -> MergeBlockPreset:
    family = request.family.strip()
    name = request.name.strip()
    if family not in BLOCK_SCHEMAS:
        raise HTTPException(status_code=400, detail="invalid_block_preset_family")
    if not name:
        raise HTTPException(status_code=400, detail="block_preset_name_required")
    weights = migrate_legacy_flux2_weights(request.weights) if family == "flux2" else request.weights
    if family == "sdxl":
        weights = expand_sdxl_native_weights(weights)
    if len(weights) != len(BLOCK_SCHEMAS[family]):
        raise HTTPException(status_code=400, detail="block_preset_weight_count_mismatch")
    preset = MergeBlockPreset(
        id=user_preset_id(family, name),
        name=name,
        family=family,
        weights=weights,
        source="user",
        description=request.description.strip(),
        compatible_schemas=[family],
    )
    try:
        return _preset_repository().save_user_preset(preset, by_name=True)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        raise HTTPException(status_code=409, detail=f"Could not save merge block preset: {exc}") from exc


@router.get("/block-presets/export", response_model=MergeBlockPresetBundle)
def export_merge_block_presets(source: str = "user", family: str = "") -> MergeBlockPresetBundle:
    presets = [preset for preset in _preset_repository().list() if preset.family != "flux"]
    if source == "user":
        presets = [preset for preset in presets if preset.source == "user" or preset.id.startswith("user:")]
    elif source != "all":
        raise HTTPException(status_code=400, detail="invalid_block_preset_export_source")
    if family:
        canonical_family = canonical_merge_schema(family.strip())
        if canonical_family not in BLOCK_SCHEMAS:
            raise HTTPException(status_code=400, detail="invalid_block_preset_family")
        presets = [preset for preset in presets if canonical_merge_schema(preset.family) == canonical_family]
    presets.sort(key=lambda item: (item.family, item.name.lower(), item.id))
    return MergeBlockPresetBundle(**{"schema": "asteria.merge.block-presets.v1", "items": presets})


@router.post("/block-presets/import", response_model=MergeBlockPresetImportResponse)
def import_merge_block_presets(request: MergeBlockPresetImportRequest) -> MergeBlockPresetImportResponse:
    if request.schema_ != "asteria.merge.block-presets.v1":
        raise HTTPException(status_code=400, detail="block_preset_import_schema_unsupported")
    repository = _preset_repository()
    existing = {preset.id: preset for preset in repository.list()}
    imported: list[MergeBlockPreset] = []
    skipped: list[str] = []
    for item in request.items:
        family = canonical_merge_schema(item.family.strip())
        name = item.name.strip()
        if family not in BLOCK_SCHEMAS or family == "flux":
            raise HTTPException(status_code=400, detail="invalid_block_preset_family")
        if not name:
            raise HTTPException(status_code=400, detail="block_preset_name_required")
        weights = migrate_legacy_flux2_weights(item.weights) if family == "flux2" else item.weights
        if family == "sdxl":
            weights = expand_sdxl_native_weights(weights)
        if len(weights) != len(BLOCK_SCHEMAS[family]):
            raise HTTPException(status_code=400, detail="block_preset_weight_count_mismatch")
        preset = MergeBlockPreset(
            id=user_preset_id(family, name, existing, item.id),
            name=name,
            family=family,
            weights=weights,
            source="user",
            description=item.description.strip(),
            derived_from=item.derived_from,
            compatible_schemas=[family],
        )
        if preset.id in existing and not request.overwrite:
            skipped.append(preset.id)
            continue
        try:
            preset = repository.save_user_preset(preset, by_name=True)
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            raise HTTPException(status_code=409, detail=f"Could not save merge block preset: {exc}") from exc
        existing[preset.id] = preset
        imported.append(preset)
    return MergeBlockPresetImportResponse(imported=len(imported), skipped=skipped, items=imported)


@router.delete("/block-presets/{preset_id:path}")
def delete_merge_block_preset(preset_id: str) -> dict[str, bool]:
    try:
        deleted = _preset_repository().delete_user_preset(preset_id)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        raise HTTPException(status_code=409, detail=f"Could not save merge block preset: {exc}") from exc
    return {"deleted": deleted}


def _validate_merge_recipe(recipe: MergeRecipe) -> None:
    if recipe.merge_type not in MERGE_TYPES:
        raise HTTPException(status_code=400, detail="invalid_merge_type")
    if recipe.normalized_merge_mode() not in MERGE_MODES:
        raise HTTPException(status_code=400, detail="invalid_merge_mode")
    if recipe.normalized_calc_mode() not in CALCULATION_MODES:
        raise HTTPException(status_code=400, detail="invalid_calc_mode")
    if recipe.block_schema not in BLOCK_SCHEMAS:
        raise HTTPException(status_code=400, detail="invalid_block_schema")
    if recipe.model_family not in BLOCK_SCHEMAS:
        raise HTTPException(status_code=400, detail="invalid_model_family")
    if merge_schema_family(recipe.block_schema) != canonical_merge_schema(recipe.model_family):
        raise HTTPException(status_code=400, detail="block_schema_must_match_model_family")
    if not recipe.safetensors:
        raise HTTPException(status_code=400, detail="safetensors_output_required")
    compatible_calc_modes = CALCULATION_MODE_COMPATIBILITY.get(recipe.normalized_merge_mode(), [])
    if compatible_calc_modes and recipe.normalized_calc_mode() not in compatible_calc_modes:
        raise HTTPException(status_code=400, detail="calc_mode_not_allowed_for_merge_mode")
    if recipe.merge_mode == "adjust_only":
        try:
            validate_single_adjust(recipe)
        except MergeExecutionError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return
    required_sources = 3 if MERGE_MODES[recipe.normalized_merge_mode()]["requires_c"] else 2
    if len([source for source in recipe.sources if source.path.strip()]) < required_sources:
        if required_sources == 3:
            raise HTTPException(status_code=400, detail="merge_recipe_requires_source_c")
        raise HTTPException(status_code=400, detail="merge_recipe_requires_at_least_two_sources")


@router.post("/recipes", response_model=MergeRecipe)
def save_merge_recipe(recipe: MergeRecipe) -> MergeRecipe:
    _validate_merge_recipe(recipe)
    try:
        preflight_anima_merge_recipe(recipe)
    except MergeExecutionError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    existing = _repository().get(recipe.id) if recipe.id else None
    existing_sources = (
        [(item.role.upper(), item.path) for item in existing.sources]
        if existing is not None
        else []
    )
    incoming_sources = [(item.role.upper(), item.path) for item in recipe.sources]
    recipe.source_fingerprints = (
        [dict(item) for item in existing.source_fingerprints]
        if existing is not None and existing_sources == incoming_sources
        else []
    )
    try:
        return _repository().save(recipe)
    except OSError as exc:
        raise HTTPException(status_code=409, detail=f"Could not save merge recipe: {exc}") from exc


@router.delete("/recipes/{recipe_id}")
def delete_merge_recipe(recipe_id: str) -> dict[str, bool]:
    try:
        deleted = _repository().delete(recipe_id)
    except OSError as exc:
        raise HTTPException(status_code=409, detail=f"Could not save merge recipe: {exc}") from exc
    return {"deleted": deleted}


@router.post("/dice/challenges", response_model=MergeDiceChallengeResponse)
def build_dice_challenges(request: MergeDiceChallengeRequest) -> MergeDiceChallengeResponse:
    count = max(1, min(request.count, 64))
    start_seed = request.start_seed if request.start_seed is not None else request.recipe.dice_seed
    if start_seed is None:
        start_seed = 1
    try:
        preflight_anima_merge_recipe(request.recipe)
    except MergeExecutionError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    items: list[MergeDiceChallengeItem] = []
    for index in range(count):
        challenge_recipe = request.recipe.model_copy(deep=True)
        challenge_recipe.dice_seed = int(start_seed) + index
        expanded_recipe = expand_dice_recipe(challenge_recipe)
        elemental_matches: list[dict[str, Any]] = []
        if request.include_elemental_report:
            try:
                elemental_matches = [match.model_dump() for match in analyze_merge_recipe(expanded_recipe).elemental_matches]
            except MergeExecutionError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        items.append(
            MergeDiceChallengeItem(
                index=index,
                dice_seed=challenge_recipe.dice_seed,
                merge_recipe_patch=_candidate_recipe_patch(expanded_recipe),
                elemental_matches=elemental_matches,
            )
        )
    report_dir = AppConfig().data_dir / "reports" / "merge-dice-challenges"
    try:
        report_dir.mkdir(parents=True, exist_ok=True)
        report_path = _unique_path(report_dir / f"{_safe_model_name(request.recipe.name, 'dice-challenge')}.json")
        report_path.write_text(
            json.dumps(
                {
                    "schema": "asteria.merge-dice-challenge.v1",
                    "created_at": datetime.now(UTC).isoformat(),
                    "recipe": request.recipe.model_dump(),
                    "count": count,
                    "start_seed": int(start_seed),
                    "include_elemental_report": request.include_elemental_report,
                    "items": [item.model_dump() for item in items],
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
    except OSError as exc:
        raise HTTPException(status_code=409, detail=f"Could not save merge dice challenge report: {exc}") from exc
    return MergeDiceChallengeResponse(report_path=str(report_path), items=items)


@router.post("/analyze")
def analyze_merge(recipe: MergeRecipe) -> dict:
    try:
        return analyze_merge_recipe(recipe).model_dump()
    except MergeExecutionError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/analyze/export")
def export_merge_analysis(recipe: MergeRecipe, format: str = "txt") -> Response:
    try:
        analysis = analyze_merge_recipe(recipe)
    except MergeExecutionError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    normalized_format = format.strip().lower()
    if normalized_format == "txt":
        return Response(content=_analysis_to_text(recipe, analysis), media_type="text/plain; charset=utf-8")
    if normalized_format == "csv":
        return Response(content=_analysis_to_csv(analysis), media_type="text/csv; charset=utf-8")
    raise HTTPException(status_code=400, detail="analysis export format must be txt or csv")


def _analysis_to_text(recipe: MergeRecipe, analysis: MergeAnalysis) -> str:
    lines = [
        f"Merge Analysis: {recipe.name}",
        f"merge_type: {recipe.merge_type}",
        f"model_family: {recipe.model_family}",
        f"block_schema: {recipe.block_schema}",
        f"common: {analysis.common_keys}",
        f"mergeable: {analysis.mergeable_keys}",
        f"skipped: {analysis.skipped_keys}",
        "",
        "Sources",
    ]
    for source in analysis.sources:
        lines.append(f"- {source.role}: {source.path} tensors={source.tensor_count}")
    lines.extend(["", "Blocks"])
    for block, count in analysis.block_counts.items():
        lines.append(f"- {block}: {count}")
    lines.extend(["", "Elemental matches"])
    if analysis.elemental_matches:
        for match in analysis.elemental_matches:
            lines.append(f"- {match.rule}: {len(match.matched_keys)}")
            for key in match.matched_keys[:10]:
                lines.append(f"  - {key}")
    else:
        lines.append("- none")
    lines.extend(["", "Shape mismatches"])
    if analysis.shape_mismatches:
        for item in analysis.shape_mismatches:
            lines.append(f"- {item.key}: {item.a_shape} vs {item.b_shape}")
    else:
        lines.append("- none")
    lines.extend(["", "Tensor differences"])
    for item in analysis.tensor_differences:
        lines.append(f"- {item.block}: max={item.max_abs} mean={item.mean_abs} key={item.key}")
    lines.extend(["", "Block similarities"])
    for item in analysis.block_similarities:
        lines.append(f"- {item.block}: mean={item.mean_percent} min={item.min_percent} attn2={item.attn2_percent}")
    lines.extend(["", "Attention similarities"])
    for item in analysis.attention_similarities:
        lines.append(f"- {item.block}: {item.similarity_percent} key={item.key}")
    return "\n".join(lines) + "\n"


def _analysis_to_csv(analysis: MergeAnalysis) -> str:
    output = StringIO()
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(["section", "block", "key", "metric", "value"])
    for block, count in analysis.block_counts.items():
        writer.writerow(["block_count", block, "", "count", count])
    for match in analysis.elemental_matches:
        writer.writerow(["elemental", "", match.rule, "matched_count", len(match.matched_keys)])
        for key in match.matched_keys:
            writer.writerow(["elemental_key", "", key, "matched", 1])
    for item in analysis.shape_mismatches:
        writer.writerow(["shape_mismatch", "", item.key, "a_shape", "x".join(map(str, item.a_shape))])
        writer.writerow(["shape_mismatch", "", item.key, "b_shape", "x".join(map(str, item.b_shape))])
    for item in analysis.tensor_differences:
        writer.writerow(["tensor_diff", item.block, item.key, "mean_abs", item.mean_abs])
        writer.writerow(["tensor_diff", item.block, item.key, "max_abs", item.max_abs])
    for item in analysis.tensor_similarities:
        writer.writerow(["tensor_similarity", item.block, item.key, "similarity_percent", item.similarity_percent])
    for item in analysis.block_similarities:
        writer.writerow(["block_similarity", item.block, "", "mean_percent", item.mean_percent])
        writer.writerow(["block_similarity", item.block, "", "min_percent", item.min_percent])
        if item.attn2_percent is not None:
            writer.writerow(["block_similarity", item.block, "", "attn2_percent", item.attn2_percent])
    for item in analysis.attention_similarities:
        writer.writerow(["attention_similarity", item.block, item.key, "similarity_percent", item.similarity_percent])
    return output.getvalue()


@router.post("/recipes/{recipe_id}/run", response_model=MergeRun)
def run_merge_recipe(recipe_id: str, persist_recipe: bool = True) -> MergeRun:
    recipe = _repository().get(recipe_id)
    if recipe is None:
        raise HTTPException(status_code=404, detail="merge_recipe_not_found")
    _prepare_merge_run(recipe)
    return _execute_merge_recipe_operation(recipe, persist_recipe=persist_recipe)


@router.post("/runs", response_model=MergeRun)
def run_current_merge(recipe: MergeRecipe) -> MergeRun:
    _validate_merge_recipe(recipe)
    snapshot = recipe.model_copy(update={
        "id": uuid4().hex, "output_path": "", "source_fingerprints": [], "created_at": "", "updated_at": "",
    })
    _prepare_merge_run(snapshot)
    return _execute_merge_recipe_operation(snapshot, persist_recipe=False)


def _prepare_merge_run(recipe: MergeRecipe) -> None:
    config = AppConfig()
    try:
        preflight_anima_merge_recipe(recipe)
        recipe.source_fingerprints = resolve_merge_source_fingerprints(
            recipe,
            ModelFingerprintService(
                config.data_dir / "config" / "model-fingerprints.json"
            ),
        )
    except (MergeExecutionError, OSError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _execute_merge_recipe_operation(recipe: MergeRecipe, *, persist_recipe: bool = True) -> MergeRun:
    coordinator = _merge_operation_coordinator()
    operation = coordinator.enqueue(
        kind="merge.recipe",
        source_actor="local",
        request_snapshot={
            "recipe": recipe.model_dump(mode="json"),
            "persist_recipe": persist_recipe,
            "merge_recipe_contract_version": CURRENT_SCHEMA_VERSIONS.merge_recipe,
            "calculation_schema_version": CURRENT_SCHEMA_VERSIONS.calculation,
            "calculation_contract_version": recipe.calculation_contract_version,
            "calculation_parameter_schema_version": recipe.calculation_parameter_schema_version,
            "calculation_implementation_revision": recipe.calculation_implementation_revision,
        },
        request_contract_version=CURRENT_SCHEMA_VERSIONS.merge_recipe,
        progress_total=1,
        progress_unit="model",
    )
    completed = coordinator.execute_operation(operation.operation_id)
    if completed.status not in {"completed", "completed_with_warnings", "failed", "cancelled", "interrupted"}:
        completed = coordinator.wait_for_terminal(operation.operation_id)
    error = _merge_operation_errors.pop(operation.operation_id, None)
    if error is not None:
        raise error
    run = _merge_operation_results.pop(operation.operation_id, None)
    if completed.status not in {"completed", "completed_with_warnings"} or run is None:
        raise HTTPException(status_code=409, detail="merge_operation_failed")
    return run


def _stored_candidate(settings: dict, candidate_id: str) -> dict:
    candidate = settings.get("merge_candidate", {}) if isinstance(settings, dict) else {}
    if isinstance(candidate, dict) and candidate.get("candidate_id") != candidate_id:
        alias = settings.get("merge_shared_candidates", {}).get(candidate_id)
        if (isinstance(alias, dict) and alias.get("shared_from") == candidate.get("candidate_id")
                and candidate.get("operation_id") == alias.get("operation_id")
                and candidate.get("source_identities") == alias.get("source_identities")
                and candidate.get("generation_snapshot") == alias.get("generation_snapshot")
                and candidate.get("candidate_state") == candidate.get("operation_state") == "completed"):
            candidate = alias
    return candidate


def _promote_in_memory_candidate(request: PromotePrecheckCandidateRequest) -> PromotePrecheckCandidateResponse:
    if request.candidate_path or request.metadata_path:
        raise HTTPException(status_code=400, detail="merge_candidate_identity_ambiguous")
    config = AppConfig()
    row = HistoryRepository(config.data_dir / "asteria.db").get(request.generation_id)
    if row is None:
        raise HTTPException(status_code=404, detail="merge_candidate_not_found")
    settings = row.get("settings")
    candidate = _stored_candidate(settings, request.candidate_id)
    if (
        row.get("status") != "completed"
        or not isinstance(candidate, dict)
        or candidate.get("artifact_type") != "merge_xyz_candidate"
        or candidate.get("candidate_state") != "completed"
        or candidate.get("operation_state") != "completed"
        or candidate.get("generation_id") != request.generation_id
        or not request.candidate_id
        or candidate.get("candidate_id") != request.candidate_id
    ):
        raise HTTPException(status_code=409, detail="merge_candidate_not_completed")
    try:
        recipe = restore_merge_runtime_recipe(candidate["normalized_recipe"], candidate["source_models"])
        identities = candidate["source_identities"]
        expected = recipe.source_fingerprints
        if not expected or len(identities) != len(expected):
            raise ValueError("candidate source provenance is missing")
        current = resolve_merge_xyz_sources(recipe, requires_source_c=recipe.normalized_runtime_contract().requires_source_c)
        if [source.metadata() for source in current] != identities or [source.fingerprint() for source in current] != expected:
            raise HTTPException(status_code=409, detail="merge_candidate_source_changed")
        preflight_anima_merge_recipe(recipe)
    except HTTPException:
        raise
    except (KeyError, ValueError, TypeError, OSError, MergeExecutionError) as exc:
        raise HTTPException(status_code=400, detail="merge_candidate_recipe_unavailable") from exc
    recipe.id = uuid4().hex
    recipe.save_model = True
    recipe.overwrite = False
    recipe.save_metadata = True
    recipe.output_name = _safe_model_name(request.output_name, f"{request.candidate_id}.safetensors")
    promoted_from = f"{candidate.get('operation_id', '')}/{request.candidate_id}"
    recipe = recipe.model_copy(update={
        "promoted_from": promoted_from, "candidate_generation_id": request.generation_id,
        "candidate_id": request.candidate_id,
    })
    run = _execute_merge_recipe_operation(recipe)
    return PromotePrecheckCandidateResponse(output_path=run.output_path, metadata_path=run.metadata_path, promoted_from=promoted_from)


@router.post("/precheck-candidates/promote", response_model=PromotePrecheckCandidateResponse)
def promote_precheck_candidate(request: PromotePrecheckCandidateRequest) -> PromotePrecheckCandidateResponse:
    if request.generation_id is not None:
        return _promote_in_memory_candidate(request)
    config = AppConfig()
    try:
        candidate = Path(request.candidate_path).resolve()
    except OSError as exc:
        raise HTTPException(status_code=400, detail="candidate_not_found") from exc
    model_root = resolve_model_root(data_dir=config.data_dir, fallback=config.model_dir)
    candidate_roots = _candidate_roots(config)
    output_folder = next((folder for folder, roots in candidate_roots.items() if any(root in candidate.parents for root in roots)), "")
    if not output_folder:
        raise HTTPException(status_code=400, detail="candidate_path_outside_precheck_cache")
    try:
        candidate_available = candidate.exists() and candidate.is_file()
    except OSError:
        candidate_available = False
    if not candidate_available or candidate.suffix.lower() != ".safetensors":
        raise HTTPException(status_code=400, detail="candidate_not_found")

    try:
        output_root = model_root / "merged" / output_folder
        output_root.mkdir(parents=True, exist_ok=True)
        output_name = _safe_model_name(request.output_name, candidate.name)
        if not output_name.lower().endswith(".safetensors"):
            output_name = f"{output_name}.safetensors"
        output_path = unique_merge_output_path(output_root / output_name)
        metadata_source = Path(request.metadata_path).resolve() if request.metadata_path else candidate.with_suffix(".asteria.merge.json").resolve()
        metadata_path = output_path.with_suffix(".asteria.merge.json")
        metadata: dict = {}
        try:
            source_available = metadata_source.exists() and metadata_source.is_file()
        except OSError:
            source_available = False
        if source_available:
            try:
                metadata = json.loads(metadata_source.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                metadata = {}
        metadata.update(
            {
                "transient": False,
                "promoted_from": str(candidate),
                "output_path": str(output_path),
            }
        )
        # The existing Merge publisher refuses collisions and rolls back only
        # files it created. Never expose a partially copied candidate.
        with TemporaryDirectory(prefix=".merge-promote-", dir=output_root) as folder:
            staging = Path(folder)
            shutil.copy2(candidate, staging / output_path.name)
            (staging / metadata_path.name).write_text(
                json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
            _publish_merge_output(staging, output_root, overwrite=False)
    except (OSError, MergeExecutionError) as exc:
        raise HTTPException(status_code=409, detail=f"Could not promote merge candidate: {exc}") from exc
    return PromotePrecheckCandidateResponse(output_path=str(output_path), metadata_path=str(metadata_path), promoted_from=str(candidate))


def _comparison_source(run_id: str):
    run = next((item for item in _run_repository().list() if item.id == run_id), None)
    if not run or not run.output_path or run.status != "completed":
        raise HTTPException(404, "merge_comparison_not_found")
    recipe = run.normalized_recipe
    generation_id = recipe.get("candidate_generation_id")
    config = AppConfig()
    history = HistoryRepository(config.data_dir / "asteria.db")
    candidate = history.get(generation_id) if type(generation_id) is int else None
    if not candidate:
        raise HTTPException(404, "merge_comparison_not_found")
    meta = _stored_candidate(candidate["settings"], recipe.get("candidate_id", ""))
    candidate = {**candidate, "settings": {**candidate["settings"], "merge_candidate": meta, "merge_xyz": meta}}
    if (meta.get("artifact_type") != "merge_xyz_candidate"
            or meta.get("generation_id") != generation_id
            or not meta.get("candidate_id") or meta["candidate_id"] != recipe.get("candidate_id")
            or recipe.get("promoted_from") != f"{meta.get('operation_id')}/{meta['candidate_id']}"):
        raise HTTPException(409, "merge_comparison_mismatch")
    service = ModelFingerprintService(config.data_dir / "config" / "model-fingerprints.json")
    return history, run, candidate, service


@router.get("/runs/{run_id}/comparison")
def saved_comparison(run_id: str, index: int = 0) -> dict:
    if index < 0:
        raise HTTPException(400, "merge_comparison_mismatch")
    history, run, candidate, service = _comparison_source(run_id)
    saved = existing_render(history, run, candidate, service)
    return describe_pair(candidate, saved, index)


@router.post("/runs/{run_id}/comparison")
@artifact_write_operation
def render_saved_comparison(run_id: str) -> dict:
    history, run, candidate, service = _comparison_source(run_id)
    saved = existing_render(history, run, candidate, service)
    if not saved:
        try:
            check_model(run, service)
            request = replay_request(candidate, run.output_path)
        except OSError as exc:
            raise HTTPException(409, "merge_comparison_model_missing") from exc
        except (ValueError, KeyError, TypeError) as exc:
            code = "merge_comparison_model_changed" if str(exc) == "merge_comparison_model_changed" else "merge_comparison_snapshot"
            raise HTTPException(409, code) from exc
        generated = _generate(request, "txt2img", merge_comparison={
            "run_id": run.id, "candidate_generation_id": candidate["id"],
            "candidate_id": run.normalized_recipe["candidate_id"],
            "output_content_hash": run.output_content_hash,
        })
        saved = history.get(generated.id)
        if not saved or saved["status"] != "completed":
            raise HTTPException(409, "merge_comparison_render_failed")
    return describe_pair(candidate, saved)


@router.delete("/precheck-candidates", response_model=ClearMergeCandidateCacheResponse)
def clear_merge_candidate_cache() -> ClearMergeCandidateCacheResponse:
    deleted_files = 0
    deleted_roots: list[str] = []
    failed_roots: list[str] = []
    seen: set[Path] = set()
    for roots in _candidate_roots(AppConfig()).values():
        for root in roots:
            if root in seen:
                continue
            try:
                root_exists = root.exists()
            except OSError:
                failed_roots.append(str(root))
                seen.add(root)
                continue
            if not root_exists:
                continue
            seen.add(root)
            try:
                file_count = sum(1 for path in root.rglob("*") if path.is_file())
            except OSError:
                failed_roots.append(str(root))
                continue
            try:
                shutil.rmtree(root)
            except OSError:
                failed_roots.append(str(root))
                continue
            deleted_files += file_count
            deleted_roots.append(str(root))
    return ClearMergeCandidateCacheResponse(deleted_files=deleted_files, deleted_roots=deleted_roots, failed_roots=failed_roots)


def _preset_weights(preset_id: str) -> str:
    for preset in _preset_repository().list():
        if preset.id == preset_id:
            return ",".join(str(round(value, 4)).rstrip("0").rstrip(".") if isinstance(value, float) else str(value) for value in preset.weights)
    return ""


def _preset_label(preset_id: str) -> str:
    for preset in _preset_repository().list():
        if preset.id == preset_id:
            return preset.name
    return preset_id


def _set_recipe_source(recipe: MergeRecipe, role: str, path: str) -> None:
    role = role.upper()
    for source in recipe.sources:
        if source.role.upper() == role:
            source.path = path
            return
    recipe.sources.append(MergeSource(role=role, path=path))


def _apply_alpha_beta(recipe: MergeRecipe, value: str) -> None:
    parts = [part for part in re.split(r"[,/:\s]+", value.strip()) if part]
    if not parts:
        raise HTTPException(status_code=400, detail="alpha_beta axis requires at least one numeric value")
    recipe.alpha = float(parts[0])
    if len(parts) > 1:
        recipe.beta = float(parts[1])


def _format_weight(value: float) -> str:
    return f"{value:.6f}".rstrip("0").rstrip(".") or "0"


def _weights_for_pinpoint(value: str, schema: list[str], fallback: float) -> list[float]:
    parts = [part for part in re.split(r"[\s,]+", value.strip()) if part]
    weights: list[float] = []
    for part in parts:
        try:
            weights.append(float(part))
        except ValueError:
            continue
    if not weights:
        return [fallback] * len(schema)
    if len(weights) < len(schema):
        weights.extend([fallback] * (len(schema) - len(weights)))
    return weights[: len(schema)]


def _pinpoint_block_ids(tokens: list[str], schema: list[str]) -> set[str]:
    raw_tokens = [part for token in tokens for part in re.split(r"[\s,]+", token.strip()) if part]
    if not raw_tokens:
        return set()
    invert = raw_tokens[0].upper() == "NOT"
    if invert:
        raw_tokens = raw_tokens[1:]
    selected: set[str] = set()
    for token in raw_tokens:
        token = token.upper()
        if "-" in token:
            start, end = [part.strip().upper() for part in token.split("-", 1)]
            if start in schema and end in schema:
                start_index = schema.index(start)
                end_index = schema.index(end)
                low, high = sorted((start_index, end_index))
                selected.update(schema[low : high + 1])
            continue
        if token in schema:
            selected.add(token)
    return set(schema).difference(selected) if invert else selected


def _apply_pinpoint_blocks(recipe: MergeRecipe, base_recipe: MergeRecipe, target: str) -> None:
    schema = BLOCK_SCHEMAS.get(recipe.block_schema, BLOCK_SCHEMAS["sdxl"])
    selected = _pinpoint_block_ids(recipe.pinpoint_blocks, schema)
    if not selected:
        return
    if target == "alpha":
        source = base_recipe.block_weights_alpha or base_recipe.block_weights
        fallback = base_recipe.alpha
        replacement = recipe.alpha
        field = "block_weights_alpha"
    elif target == "beta":
        source = base_recipe.block_weights_beta
        fallback = base_recipe.beta
        replacement = recipe.beta
        field = "block_weights_beta"
    else:
        return
    weights = _weights_for_pinpoint(source, schema, fallback)
    for block_id in selected:
        weights[schema.index(block_id)] = replacement
    setattr(recipe, field, ",".join(_format_weight(weight) for weight in weights))


PINPOINT_ADJUST_TARGETS = {
    "IN": "detail_noise_1",
    "OUT": "detail_noise_2",
    "OUT2": "detail_noise_3",
    "CONT": "contrast_detail",
    "BRI": "brightness",
    "COL1": "color_tone_1",
    "COL2": "color_tone_2",
    "COL3": "color_tone_3",
}


def _apply_pinpoint_axes(recipe: MergeRecipe, base_recipe: MergeRecipe, axes: list[XYZAxis]) -> None:
    targets = {axis.target.strip().lower() for axis in axes}
    if "pinpoint_blocks" in targets:
        if "alpha" in targets:
            _apply_pinpoint_blocks(recipe, base_recipe, "alpha")
        if "beta" in targets:
            _apply_pinpoint_blocks(recipe, base_recipe, "beta")
    if recipe.pinpoint_elements and "alpha" in targets:
        additions = [f"{element}:{_format_weight(recipe.alpha)}" for element in recipe.pinpoint_elements if element]
        if additions:
            existing = base_recipe.elemental_rules.strip()
            recipe.elemental_rules = f"{existing},{','.join(additions)}" if existing else ",".join(additions)
        recipe.alpha = base_recipe.alpha
    if recipe.pinpoint_adjust and "alpha" in targets:
        adjust_key = PINPOINT_ADJUST_TARGETS.get(recipe.pinpoint_adjust.strip().upper())
        if adjust_key:
            values = dict(base_recipe.adjust_values)
            values[adjust_key] = recipe.alpha
            recipe.adjust_values = values
            recipe.alpha = base_recipe.alpha


def _apply_precheck_axis(recipe: MergeRecipe, target: str, value: str, data_dir) -> None:
    target = target.strip().lower()
    if target.startswith("adjust_"):
        recipe.adjust_values[target.removeprefix("adjust_")] = float(value)
    elif target == "alpha":
        recipe.alpha = float(value)
    elif target == "beta":
        recipe.beta = float(value)
    elif target == "alpha_beta":
        _apply_alpha_beta(recipe, value)
    elif target in {"model_a", "model_b", "model_c"}:
        _set_recipe_source(recipe, target.rsplit("_", 1)[1], value)
    elif target == "merge_mode":
        recipe.merge_mode = value
    elif target == "calculation_mode":
        recipe.calc_mode = value
        if value in ASTERIA_CALCULATION_MODES:
            contract = calculation_mode_contract(value)
            recipe.calculation_contract_version = str(contract["contract_version"])
            recipe.calculation_parameter_schema_version = int(
                contract["parameter_schema_version"]
            )
            recipe.calculation_implementation_revision = str(
                contract["implementation_revision"]
            )
            recipe.calculation_parameters = normalize_calculation_parameters(value, {})
        else:
            recipe.calculation_contract_version = CALCULATION_CONTRACT_VERSION
            recipe.calculation_parameter_schema_version = (
                CALCULATION_PARAMETER_SCHEMA_VERSION
            )
            recipe.calculation_implementation_revision = (
                CALCULATION_IMPLEMENTATION_REVISION
            )
            recipe.calculation_parameters = {}
    elif target == "mbw_preset":
        recipe.block_weight_preset = value
        weights = _preset_weights(value)
        if weights:
            recipe.block_weights_alpha = weights
    elif target == "mbw_alpha":
        recipe.block_weights_alpha = (
            migrate_legacy_flux2_weight_text(value) if recipe.block_schema == "flux2" else value
        )
    elif target == "mbw_beta":
        recipe.block_weights_beta = (
            migrate_legacy_flux2_weight_text(value) if recipe.block_schema == "flux2" else value
        )
    elif target == "pinpoint_blocks":
        recipe.pinpoint_blocks = [item.strip() for item in re.split(r"[\s,]+", value) if item.strip()]
    elif target == "pinpoint_adjust":
        recipe.pinpoint_adjust = value.strip().upper()
    elif target in {"pinpoint_element", "pinpoint_element_ext", "effective"}:
        recipe.pinpoint_elements = [value.strip()] if value.strip() else []
    elif target == "elemental":
        recipe.elemental_rules = value
    elif target == "dice":
        recipe.dice_mode = value


def _apply_precheck_generation_axis(request: Txt2ImgRequest, target: str, value: str) -> None:
    target = target.strip().lower()
    if target == "seed":
        request.seed = int(value)
    elif target == "prompt":
        request.prompt = value
    elif target in {"checkpoint", "model", "model_slot:checkpoint"}:
        request.model_slot_overrides["checkpoint"] = value
    elif target in {"vae", "model_slot:vae"}:
        request.vae = value
    elif target == "sampler":
        request.sampler = value
    elif target == "scheduler":
        request.scheduler = value
    elif target == "steps":
        request.steps = int(value)
    elif target in {"cfg", "cfg_scale"}:
        request.cfg_scale = float(value)
    elif target == "hires_upscaler":
        request.hires_upscaler = value
    elif target in {"hires_denoise", "hires_denoising_strength"}:
        request.hires_denoising_strength = float(value)


def _merge_uses_beta(recipe: MergeRecipe) -> bool:
    return recipe.normalized_calc_mode() in {"tensor", "tensor2"} or bool(
        MERGE_MODES.get(recipe.normalized_merge_mode(), {}).get("uses_beta", False)
    )


def _validate_merge_xyz_precheck_axes(request: MergeXYZPrecheckRequest) -> MergeXYZPlan:
    uses_beta = _merge_uses_beta(request.recipe)
    try:
        plan = normalize_merge_xyz_axes(
            request.axes,
            allowed_targets=MERGE_XYZ_CANONICAL_TARGETS,
            uses_beta=uses_beta,
            merge_type=request.recipe.merge_type,
            model_family=request.recipe.model_family,
        )
    except MergeXYZValidationError as exc:
        raise HTTPException(status_code=400, detail=exc.detail) from exc
    for axis, normalized in zip(request.axes, plan.axes, strict=True):
        if request.recipe.merge_mode == "adjust_only":
            if not normalized.target.startswith("adjust_") and normalized.target not in {
                "seed", "prompt", "sampler", "scheduler", "hybrid_curve",
            }:
                raise HTTPException(status_code=400, detail="xyz_precheck_noop_axis_target")
        elif normalized.target.startswith("adjust_"):
            raise HTTPException(status_code=400, detail="xyz_precheck_noop_axis_target")
        axis.target = normalized.target
        axis.label = normalized.label
        axis.values = list(normalized.values)
    return plan


class SharedCandidateRating(BaseModel):
    rating: int = Field(ge=0, le=5)


@router.patch("/shared-candidates/{generation_id}/{candidate_id}")
def rate_shared_candidate(generation_id: int, candidate_id: str, payload: SharedCandidateRating):
    repo = HistoryRepository(AppConfig().data_dir / "asteria.db")
    if not repo.rate_shared_candidate(generation_id, candidate_id, payload.rating):
        raise HTTPException(status_code=404, detail="merge_candidate_not_found")
    return {"rating": payload.rating}


@router.post("/xyz-precheck/sharing")
def preview_merge_xyz_sharing(request: MergeXYZPrecheckRequest):
    """Lightweight draft advice. Actual execution still verifies parents and recalculates every key."""
    plan = _validate_merge_xyz_precheck_axes(request)
    try:
        representatives = _validate_merge_xyz_candidate_contracts(request, plan, AppConfig().data_dir)
    except (MergeExecutionError, MergeRuntimeContractError, MergeXYZValidationError, ValueError):
        return {"representatives": []}
    return {"representatives": representatives}


def _render_key(recipe: MergeRecipe, normalized: dict, generation: dict) -> str | None:
    """Within one XYZ run, compare evaluated inputs, never card names or rendered pixels."""
    if generation.get("seed", -1) < 0 or recipe.dice_mode or recipe.normalized_calc_mode() == "plus random":
        return None
    if recipe.elemental_rules and recipe.dice_seed is None:
        return None
    if generation.get("subseed_strength") and generation.get("subseed", -1) < 0:
        return None
    for field in ("prompt", "negative_prompt", "hires_prompt", "hires_negative_prompt"):
        if any(token in (generation.get(field) or "") for token in ("__", "{", "|")):
            return None
    contract = {k: v for k, v in normalized.items() if k not in {"recipe_name", "recipe_id"}}
    for name in ("block_weights", "block_weights_alpha", "block_weights_beta"):
        raw = contract.get(name, "")
        if raw and ":" not in raw:
            try:
                contract[name] = [float(x) for x in raw.split(",")]
            except ValueError:
                return None
    data = json.dumps([contract, generation], sort_keys=True, separators=(",", ":"))
    return sha256(data.encode("utf-8")).hexdigest()


def _validate_merge_xyz_candidate_contracts(
    request: MergeXYZPrecheckRequest,
    plan: MergeXYZPlan,
    data_dir: Path,
) -> list[int]:
    seen: dict[str, int] = {}
    representatives = []
    for planned_candidate in iter_merge_xyz_candidates(plan):
        candidate_recipe = request.recipe.model_copy(deep=True)
        cell = request.base.model_copy(deep=True)
        for axis, value in zip(
            request.axes,
            planned_candidate.values,
            strict=True,
        ):
            _apply_precheck_axis(
                candidate_recipe,
                axis.target,
                str(value),
                data_dir,
            )
            _apply_precheck_generation_axis(cell, axis.target, str(value))
        resolve_xyz_hybrid(cell, request.axes, planned_candidate.values)
        _apply_pinpoint_axes(candidate_recipe, request.recipe, request.axes)
        contract = normalize_merge_runtime_recipe(candidate_recipe)
        key = _render_key(candidate_recipe, contract.model_dump(mode="json"), cell.model_dump(mode="json"))
        index = planned_candidate.index + 1
        representatives.append(seen.setdefault(key, index) if key else index)
    return representatives



def _merge_xyz_effective_dimensions(request: MergeXYZPrecheckRequest) -> tuple[int, int]:
    width = request.base.width
    height = request.base.height
    if not request.base.hires_enabled:
        return width, height
    scale = max(1.0, float(request.base.hires_scale))
    return (
        request.base.hires_resize_width or max(1, round(width * scale)),
        request.base.hires_resize_height or max(1, round(height * scale)),
    )


def _merge_xyz_confirmation_fingerprint(
    request: MergeXYZPrecheckRequest,
    source_identities: tuple[MergeXYZSourceIdentity, ...],
) -> str:
    payload = request.model_dump(mode="json", exclude={"confirmation_fingerprint"})
    payload["source_identities"] = [source.metadata() for source in source_identities]
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return sha256(canonical.encode("utf-8")).hexdigest()


def _merge_xyz_estimate_response(
    request: MergeXYZPrecheckRequest,
    plan: MergeXYZPlan,
    source_identities: tuple[MergeXYZSourceIdentity, ...],
    representatives: list[int],
) -> MergeXYZEstimateResponse:
    width, height = _merge_xyz_effective_dimensions(request)
    estimate = estimate_merge_xyz_resources(
        plan,
        tile_width=width,
        tile_height=height,
        source_sizes=[source.size_bytes for source in source_identities],
    )
    raw_staging = estimate.raw_rgb_staging_bytes if request.contact_sheet else 0
    temporary_lower = estimate.temporary_bytes_lower_bound if request.contact_sheet else 0
    temporary_upper = estimate.temporary_bytes_upper_bound if request.contact_sheet else 0
    png_representable = estimate.png_representable or not request.contact_sheet
    requires_confirmation = (
        plan.total_count > 64
        or temporary_upper >= 4 * 1024 * 1024 * 1024
        or estimate.final_width > 32768
        or estimate.final_height > 32768
    )
    warning_severity = "blocked" if not png_representable else ("warning" if requires_confirmation else "info")
    return MergeXYZEstimateResponse(
        representatives=representatives,
        render_count=plan.total_count if request.render_duplicates else len(set(representatives)),
        candidate_count=estimate.candidate_count,
        axis_counts=[len(axis.values) for axis in plan.axes],
        order="x-fastest",
        final_width=estimate.final_width,
        final_height=estimate.final_height,
        raw_rgb_staging_bytes=raw_staging,
        temporary_bytes_lower_bound=temporary_lower,
        temporary_bytes_upper_bound=temporary_upper,
        source_size_lower_bound_bytes=estimate.source_size_lower_bound_bytes,
        duration_seconds=estimate.duration_seconds,
        duration_label=estimate.duration_label,
        png_representable=png_representable,
        warning_severity=warning_severity,
        requires_confirmation=requires_confirmation,
        confirmation_fingerprint=_merge_xyz_confirmation_fingerprint(request, source_identities),
    )


def _candidate_axis(axis: XYZAxis | None, value: str | None, order: str) -> dict[str, str]:
    if axis is None or value is None:
        return {"order": order, "target": "", "label": "", "value": "", "display": ""}
    target = axis.target.strip()
    display = _preset_label(value) if target.lower() == "mbw_preset" else value
    return {
        "order": order,
        "target": target,
        "label": axis.label.strip() or target,
        "value": value,
        "display": display,
    }


def _candidate_recipe_patch(recipe: MergeRecipe) -> dict[str, Any]:
    return {
        "merge_type": recipe.merge_type,
        "merge_mode": recipe.merge_mode,
        "calc_mode": recipe.calc_mode,
        "alpha": recipe.alpha,
        "beta": recipe.beta,
        "block_weights": recipe.block_weights,
        "block_weight_preset": recipe.block_weight_preset,
        "block_weights_alpha": recipe.block_weights_alpha,
        "block_weights_beta": recipe.block_weights_beta,
        "include_blocks": recipe.include_blocks,
        "exclude_blocks": recipe.exclude_blocks,
        "pinpoint_blocks": recipe.pinpoint_blocks,
        "pinpoint_elements": recipe.pinpoint_elements,
        "elemental_rules": recipe.elemental_rules,
        "calculation_option": recipe.calculation_option,
        "calculation_contract_version": recipe.calculation_contract_version,
        "calculation_parameter_schema_version": recipe.calculation_parameter_schema_version,
        "calculation_parameters": recipe.resolved_calculation_parameters(),
        "calculation_implementation_revision": recipe.calculation_implementation_revision,
        "dice_mode": recipe.dice_mode,
        "dice_seed": recipe.dice_seed,
        "dice_ranges": recipe.dice_ranges,
        "adjust_values": recipe.adjust_values,
    }


def _candidate_source_models(recipe: MergeRecipe) -> dict[str, str]:
    return {source.role.upper(): source.path for source in recipe.sources if source.path}


def _candidate_overlay_label(candidate_id: str, axes: dict[str, dict[str, str]]) -> str:
    lines = [candidate_id]
    x_axis = axes.get("x") or {}
    y_axis = axes.get("y") or {}
    z_axis = axes.get("z") or {}
    if x_axis.get("target"):
        lines.append(f"X {x_axis.get('display') or x_axis.get('value')}")
    if y_axis.get("target"):
        lines.append(f"Y {y_axis.get('display') or y_axis.get('value')}")
    if z_axis.get("target"):
        lines.append(f"Z {z_axis.get('display') or z_axis.get('value')}")
    return "\n".join(lines)


def _candidate_image_paths(generation_paths: list[str]) -> list[Path]:
    paths: list[Path] = []
    for value in generation_paths:
        path = Path(value)
        if (
            _path_exists(path)
            and _path_is_file(path)
            and path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}
            and ".effective-diff" not in path.stem
        ):
            paths.append(path)
    return paths


def _uses_effective_axis(axes: list[XYZAxis]) -> bool:
    return any(axis.target.strip().lower() == "effective" for axis in axes)


def _effective_diff_path(image_path: Path) -> Path:
    return image_path.with_name(f"{image_path.stem}.effective-diff.png")


def _effective_diff_record(base_image_path: Path, image_path: Path) -> dict[str, Any]:
    with Image.open(base_image_path) as base_image, Image.open(image_path) as candidate_image:
        base = base_image.convert("RGB")
        candidate = candidate_image.convert("RGB")
        if candidate.size != base.size:
            candidate = candidate.resize(base.size)
        base_array = np.asarray(base, dtype=np.int16)
        candidate_array = np.asarray(candidate, dtype=np.int16)
        abs_diff = np.abs(candidate_array - base_array).astype(np.uint8)
        thresholded = (abs_diff > 20).astype(np.uint8)
        diff_percent = float(np.count_nonzero(thresholded) * 100 / max(abs_diff.size, 1))
        diff_image = Image.fromarray(np.bitwise_not(abs_diff), mode="RGB")
    diff_path = _effective_diff_path(image_path)
    diff_image.save(diff_path)
    return {
        "diff_percent": round(diff_percent, 6),
        "diff_image_path": str(diff_path),
        "threshold": 20,
    }


def _attach_effective_checks(cells: list[XYZCellResult]) -> None:
    if len(cells) < 1:
        return
    first_images = _candidate_image_paths(cells[0].generation.output_paths)
    if not first_images:
        return
    baseline_path = first_images[0]
    baseline_candidate = cells[0].candidate
    baseline_candidate["effective_check"] = {
        "baseline": True,
        "baseline_candidate_id": baseline_candidate.get("candidate_id", "C-001"),
        "baseline_image_path": str(baseline_path),
        "diff_percent": 0,
        "diff_image_path": "",
        "threshold": 20,
    }
    for cell in cells[1:]:
        candidate_images = _candidate_image_paths(cell.generation.output_paths)
        candidate = cell.candidate
        if not candidate_images:
            candidate["effective_check"] = {
                "baseline": False,
                "baseline_candidate_id": baseline_candidate.get("candidate_id", "C-001"),
                "baseline_image_path": str(baseline_path),
                "diff_percent": None,
                "diff_image_path": "",
                "threshold": 20,
                "error": "candidate_image_not_found",
            }
            continue
        diff_record = _effective_diff_record(baseline_path, candidate_images[0])
        candidate["effective_check"] = {
            "baseline": False,
            "baseline_candidate_id": baseline_candidate.get("candidate_id", "C-001"),
            "baseline_image_path": str(baseline_path),
            **diff_record,
        }
        cell.generation.output_paths = [*cell.generation.output_paths, diff_record["diff_image_path"]]


def _write_candidate_sidecars(generation: XYZCellResult, candidate: dict[str, Any]) -> list[str]:
    targets: list[tuple[Path, str]] = []
    for image_path in _candidate_image_paths(generation.generation.output_paths):
        sidecar_path = image_path.with_suffix(".asteria.merge-candidate.json")
        targets.append((sidecar_path, str(image_path)))
    checkpoint_path_text = str(candidate.get("candidate_checkpoint_path") or "").strip()
    checkpoint_path = Path(checkpoint_path_text) if checkpoint_path_text else None
    if checkpoint_path is not None and _path_exists(checkpoint_path) and _path_is_file(checkpoint_path):
        targets.append(
            (
                checkpoint_path.with_suffix(".asteria.merge-candidate.json"),
                candidate["image_paths"][0] if candidate.get("image_paths") else "",
            )
        )
    sidecars = [str(path) for path, _image_path in targets]
    known = set(generation.generation.output_paths)
    generation.generation.output_paths.extend(
        path for path in sidecars if path not in known
    )
    candidate["output_paths"] = list(generation.generation.output_paths)
    for sidecar_path, image_path in targets:
        payload = {
            "schema": "asteria.merge-candidate.v1",
            "written_at": datetime.now(UTC).isoformat(),
            **candidate,
            "image_path": image_path,
        }
        sidecar_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    if sidecars:
        _update_output_paths_safely(
            HistoryRepository(AppConfig().data_dir / "asteria.db"),
            generation.generation.id,
            generation.generation.output_paths,
        )
    return sidecars


def _refresh_generation_json_sidecars(generation: XYZCellResult) -> None:
    for raw_path in generation.generation.output_paths:
        path = Path(raw_path)
        if not path.name.endswith(".asteria.json"):
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                continue
            payload["settings"] = generation.generation.settings
            path.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except (OSError, json.JSONDecodeError):
            continue


def _artifact_content_hashes(paths: list[Path]) -> list[dict[str, object]]:
    hashes: list[dict[str, object]] = []
    for path in paths:
        digest = sha256()
        size = 0
        with path.open("rb") as handle:
            while chunk := handle.read(1024 * 1024):
                size += len(chunk)
                digest.update(chunk)
        hashes.append(
            {
                "algorithm": "sha256",
                "version": 1,
                "file_size": size,
                "path": str(path),
                "value": digest.hexdigest(),
            }
        )
    return hashes


def _update_output_paths_safely(repository: HistoryRepository, generation_id: int, output_paths: list[str]) -> None:
    try:
        repository.update_output_paths(generation_id, output_paths)
    except (OSError, sqlite3.Error, ValueError):
        return


def _update_settings_safely(repository: HistoryRepository, generation_id: int, settings: dict[str, Any]) -> None:
    try:
        repository.update_settings(generation_id, settings)
    except (OSError, sqlite3.Error, ValueError):
        return


def _rewrite_merge_xyz_generation_metadata(cell: XYZCellResult) -> None:
    generation = cell.generation
    sidecars = MetadataWriter().write_generation_sidecars(
        {
            "generation_id": generation.id,
            "status": generation.status,
            "profile": generation.profile,
            "prompt": generation.prompt,
            "expanded_prompt": generation.expanded_prompt,
            "negative_prompt": generation.negative_prompt,
            "settings": generation.settings,
            "model_slots": generation.model_slots,
            "loras": [lora.model_dump() for lora in generation.loras],
            "embeddings": generation.embeddings,
        },
        [str(path) for path in _candidate_image_paths(generation.output_paths)],
    )
    known = set(generation.output_paths)
    generation.output_paths.extend(path for path in sidecars if path not in known)


def _build_candidate_metadata(
    *,
    operation_id: str,
    index: int,
    axes: list[XYZAxis],
    values: tuple[str, ...],
    labels: dict[str, str],
    candidate_recipe: MergeRecipe,
    normalized_recipe: dict[str, Any],
    source_identities: tuple[MergeXYZSourceIdentity, ...],
    generation_snapshot: dict[str, Any],
    generation: XYZCellResult,
) -> dict[str, Any]:
    candidate_id = f"C-{index + 1:03d}"
    values = tuple(
        "N/A" if axis.hybrid_curves and not generation_snapshot.get("hybrid") else value
        for axis, value in zip(axes, values, strict=True)
    )
    x_axis = _candidate_axis(axes[0] if len(axes) > 0 else None, str(values[0]) if len(values) > 0 else None, "x")
    y_axis = _candidate_axis(axes[1] if len(axes) > 1 else None, str(values[1]) if len(values) > 1 else None, "y")
    z_axis = _candidate_axis(axes[2] if len(axes) > 2 else None, str(values[2]) if len(values) > 2 else None, "z")
    axes_payload = {"x": x_axis, "y": y_axis, "z": z_axis}
    overlay_label = _candidate_overlay_label(candidate_id, axes_payload)
    image_paths = [str(path) for path in _candidate_image_paths(generation.generation.output_paths)]
    return {
        "artifact_type": "merge_xyz_candidate",
        "operation_id": operation_id,
        "candidate_id": candidate_id,
        "candidate_index": index + 1,
        "labels": labels,
        "overlay_label": overlay_label,
        "image_label_mode": "display_only",
        "axes": axes_payload,
        "axis_values": [
            {
                "target": axis.target,
                "label": axis.label.strip() or axis.target,
                "value": str(value),
                "display": _preset_label(str(value)) if axis.target.strip().lower() == "mbw_preset" else str(value),
            }
            for axis, value in zip(axes, values, strict=True)
        ],
        "merge_recipe_patch": _candidate_recipe_patch(candidate_recipe),
        "normalized_recipe": normalized_recipe,
        "resolved_mbw": {
            "block_schema": normalized_recipe.get("block_schema"),
            "block_weights": normalized_recipe.get("block_weights"),
            "block_weights_alpha": normalized_recipe.get("block_weights_alpha"),
            "block_weights_beta": normalized_recipe.get("block_weights_beta"),
        },
        "calculation": {
            "mode": normalized_recipe.get("calculation_mode_id"),
            "option": normalized_recipe.get("calculation_option"),
            "merge_mode": normalized_recipe.get("merge_mode"),
            "contract_version": normalized_recipe.get("calculation_contract_version"),
            "parameter_schema_version": normalized_recipe.get(
                "calculation_parameter_schema_version"
            ),
            "parameters": normalized_recipe.get("calculation_parameters"),
            "implementation_revision": normalized_recipe.get(
                "calculation_implementation_revision"
            ),
        },
        "source_models": _candidate_source_models(candidate_recipe),
        "source_identities": [source.metadata() for source in source_identities],
        "generation_snapshot": generation_snapshot,
        "seed": generation.generation.settings.get("seed", generation_snapshot.get("seed")),
        "runtime_adapter": generation.generation.settings.get("runtime_adapter", "comfy_workflow"),
        "workflow_mapping_id": f"{generation.generation.profile}_txt2img",
        "candidate_state": "completed",
        "operation_state": "partial",
        "generation_id": generation.generation.id,
        "image_paths": image_paths,
        "rating": 0,
        "favorite": False,
    }


def _merge_runtime_source_payload(
    model_family: str,
    sources: tuple[MergeXYZSourceIdentity, ...],
) -> tuple[str, dict[str, str], dict[str, str] | None]:
    by_role = {source.role: source for source in sources}
    slot = "checkpoint" if model_family == "sdxl" else "diffusion_model"
    source_b = {slot: by_role["B"].path} if "B" in by_role else {}
    source_c = {slot: by_role["C"].path} if "C" in by_role else None
    return by_role["A"].path, source_b, source_c


@contextmanager
def _merge_xyz_runtime_session(config: AppConfig):
    client = ComfyClient(config.comfy_base_url)
    try:
        comfy_admission.retry_deferred_cleanup(client)
    except (ComfyCleanupPendingError, RuntimeErrorResponse, TimeoutError, OSError) as exc:
        raise HTTPException(status_code=503, detail="comfy_cleanup_pending") from exc
    try:
        lease = comfy_admission.acquire("xyz", timeout_seconds=30.0)
    except ComfyCleanupPendingError as exc:
        raise HTTPException(status_code=409, detail="comfy_cleanup_pending") from exc
    except (ComfyAdmissionTimeoutError, ComfyAdmissionError) as exc:
        raise HTTPException(status_code=409, detail="comfy_admission_busy") from exc
    try:
        yield lease.token
    finally:
        try:
            acknowledge_comfy_cleanup(
                service=comfy_admission,
                lease=lease,
                client=client,
                fence_workflow={
                    "1": {
                        "class_type": "AsteriaCleanupFence",
                        "inputs": {"contract_version": MERGE_RUNTIME_CONTRACT_VERSION},
                    }
                },
                timeout_seconds=60.0,
                runtime_owner=RuntimeProcessManager(config, client).owned_listener(),
            )
        except (ComfyCleanupPendingError, RuntimeErrorResponse, TimeoutError, OSError) as exc:
            raise HTTPException(status_code=503, detail="comfy_cleanup_pending") from exc
        finally:
            lease.release(defer_cleanup=comfy_admission.cleanup_pending_for(lease.token))


def _previous_image_matches(paths, expected) -> bool:
    if not expected:
        return False
    try:
        images = _candidate_image_paths(paths)
        return bool(images) and _artifact_content_hashes(images) == expected
    except (OSError, ValueError, TypeError):
        return False


def _current_candidate_key(request, planned, identities, data_dir):
    recipe = request.recipe.model_copy(deep=True)
    recipe.output_name = ""
    recipe.save_model = False
    recipe.source_fingerprints = [source.fingerprint() for source in identities]
    cell = request.base.model_copy(deep=True)
    for axis, value in zip(request.axes, planned.values, strict=True):
        _apply_precheck_axis(recipe, axis.target, str(value), data_dir)
        _apply_precheck_generation_axis(cell, axis.target, str(value))
    resolve_xyz_hybrid(cell, request.axes, planned.values)
    _apply_pinpoint_axes(recipe, request.recipe, request.axes)
    cell.runtime = "comfy_workflow"
    slot = "checkpoint" if recipe.model_family == "sdxl" else "diffusion_model"
    cell.model_slot_overrides[slot] = identities[0].path
    normalized = normalize_merge_runtime_recipe(recipe).model_dump(mode="json")
    return _render_key(recipe, normalized, cell.model_dump(mode="json"))


@router.post("/xyz-precheck/previous", response_model=XYZPlotResponse | None)
def previous_merge_xyz(request: MergeXYZPrecheckRequest) -> XYZPlotResponse | None:
    """Reopen an entire matching comparison on request. Never write history or render."""
    plan = _validate_merge_xyz_precheck_axes(request)
    if request.render_duplicates:
        return None
    data_dir = AppConfig().data_dir
    history = HistoryRepository(data_dir / "asteria.db")
    try:
        contract = normalize_merge_runtime_recipe(request.recipe)
        identities = resolve_merge_xyz_sources(request.recipe, requires_source_c=contract.requires_source_c)
        keys = [_current_candidate_key(request, item, identities, data_dir)
                for item in iter_merge_xyz_candidates(plan)]
    except (MergeRuntimeContractError, MergeXYZValidationError, MergeExecutionError, ValueError, OSError):
        return None
    if not all(keys):
        return None
    for grid_id in history.merge_comparisons(request.base.profile, len(keys)):
        group = history.get(grid_id)
        if not group or group["settings"].get("axes") != [a.model_dump(mode="json") for a in request.axes]:
            continue
        entries = group["settings"].get("cells", [])
        if not isinstance(entries, list) or len(entries) != len(keys):
            continue
        cells = []
        operation = None
        try:
            for index, (item, expected) in enumerate(zip(entries, keys, strict=True)):
                row = history.get(item["generation_id"])
                if not row or row["status"] != "completed":
                    break
                meta = _stored_candidate(row["settings"], f"C-{index + 1:03d}")
                if (meta.get("candidate_index") != index + 1 or meta.get("generation_id") != row["id"]
                        or meta.get("candidate_state") != "completed" or meta.get("operation_state") != "completed"
                        or meta.get("source_identities") != [i.metadata() for i in identities]
                        or not meta.get("operation_id") or operation not in (None, meta["operation_id"])):
                    break
                operation = meta["operation_id"]
                if _render_key(request.recipe, meta["normalized_recipe"], meta["generation_snapshot"]) != expected:
                    break
                if not _previous_image_matches(row["output_paths"], meta.get("output_content_hashes")):
                    break
                cells.append(XYZCellResult(index=index, labels=meta["labels"], generation=row, candidate=meta))
        except (KeyError, TypeError, ValueError, AttributeError, OSError):
            continue
        if len(cells) == len(keys):
            # The grid stores only the optional contact sheet; each cell owns its output paths.
            sheets = [str(p) for p in _candidate_image_paths(group["output_paths"])]
            return XYZPlotResponse(id=grid_id, status=group["status"], profile=group["profile"],
                                   axes=request.axes, cells=cells, output_paths=sheets,
                                   contact_sheet_path=sheets[0] if sheets else "")
    return None


@router.post("/xyz-precheck", response_model=XYZPlotResponse)
@artifact_write_operation
def run_merge_xyz_precheck(request: MergeXYZPrecheckRequest) -> XYZPlotResponse:
    _validate_merge_xyz_precheck_axes(request)
    config = AppConfig()
    data_dir = config.data_dir
    if request.base.profile != request.recipe.model_family:
        raise HTTPException(status_code=400, detail="xyz_precheck_profile_family_mismatch")
    try:
        initial_contract = normalize_merge_runtime_recipe(request.recipe)
        plan = normalize_merge_xyz_axes(
            request.axes,
            allowed_targets=MERGE_XYZ_CANONICAL_TARGETS,
            uses_beta=_merge_uses_beta(request.recipe),
            merge_type=request.recipe.merge_type,
            model_family=request.recipe.model_family,
        )
        representatives = _validate_merge_xyz_candidate_contracts(request, plan, data_dir)
        source_identities = resolve_merge_xyz_sources(
            request.recipe,
            requires_source_c=initial_contract.requires_source_c,
        )
        preflight_anima_merge_architecture(
            request.recipe,
            {
                identity.role: Path(identity.path)
                for identity in source_identities
            },
        )
    except (MergeExecutionError, MergeRuntimeContractError, MergeXYZValidationError) as exc:
        detail = exc.detail if isinstance(exc, MergeXYZValidationError) else str(exc)
        raise HTTPException(status_code=400, detail=detail) from exc

    estimate = _merge_xyz_estimate_response(request, plan, source_identities, representatives)
    if not estimate.png_representable:
        raise HTTPException(status_code=400, detail="xyz_precheck_contact_sheet_too_large")
    provided_fingerprint = request.confirmation_fingerprint.strip()
    if provided_fingerprint and provided_fingerprint != estimate.confirmation_fingerprint:
        raise HTTPException(status_code=409, detail="xyz_precheck_confirmation_stale")
    if estimate.requires_confirmation and not provided_fingerprint:
        raise HTTPException(status_code=409, detail="xyz_precheck_confirmation_required")

    operation_id = f"merge-xyz-{uuid4().hex}"
    base_snapshot = request.base.model_copy(deep=True)
    source_a_path, source_b, source_c = _merge_runtime_source_payload(request.recipe.model_family, source_identities)
    model_slot = "checkpoint" if request.recipe.model_family == "sdxl" else "diffusion_model"
    cells: list[XYZCellResult] = []
    contact_sheet_warning = ""
    contact_sheet_stager: XYZContactSheetStager | None = None
    if request.contact_sheet:
        try:
            contact_sheet_stager = XYZContactSheetStager(
                axes=[
                    XYZGridAxis(
                        key=axis.label.strip() or axis.target.strip() or f"axis_{index + 1}",
                        label=axis.label.strip() or axis.target.strip() or f"axis_{index + 1}",
                        values=tuple(str(value) for value in axis.values),
                    )
                    for index, axis in enumerate(request.axes)
                ],
                output_dir=_output_dir_for(_data_dir(), request.base.profile),
                operation_id=operation_id,
            )
        except (OSError, ValueError, MemoryError):
            contact_sheet_warning = "contact_sheet_creation_failed"
    try:
        with _merge_xyz_runtime_session(config) as lease_token:
            rendered = {}
            for planned_candidate in iter_merge_xyz_candidates(plan):
                index = planned_candidate.index
                values = planned_candidate.values
                candidate_recipe = request.recipe.model_copy(deep=True)
                candidate_recipe.id = f"{operation_id}-{index + 1:04d}"
                candidate_recipe.name = f"{request.recipe.name} precheck {index + 1}"
                candidate_recipe.output_name = ""
                candidate_recipe.save_model = False
                candidate_recipe.source_fingerprints = [
                    source.fingerprint() for source in source_identities
                ]
                labels: dict[str, str] = {}
                for axis, value in zip(request.axes, values, strict=True):
                    value_text = str(value)
                    labels[axis.label.strip() or axis.target] = value_text
                    _apply_precheck_axis(candidate_recipe, axis.target, value_text, data_dir)
                _apply_pinpoint_axes(candidate_recipe, request.recipe, request.axes)
                try:
                    normalized_contract = normalize_merge_runtime_recipe(candidate_recipe)
                except MergeRuntimeContractError as exc:
                    raise HTTPException(status_code=400, detail=str(exc)) from exc
                normalized_recipe = normalized_contract.model_dump(mode="json")

                cell_request = base_snapshot.model_copy(deep=True)
                for axis, value in zip(request.axes, values, strict=True):
                    _apply_precheck_generation_axis(cell_request, axis.target, str(value))
                if not resolve_xyz_hybrid(cell_request, request.axes, values):
                    for axis in request.axes:
                        if axis.hybrid_curves:
                            labels[axis.label.strip() or axis.target] = "N/A"
                cell_request.runtime = "comfy_workflow"
                cell_request.model_slot_overrides[model_slot] = source_a_path
                generation_snapshot = cell_request.model_dump(mode="json")
                merge_runtime_context: dict[str, Any] = {
                    "contract_version": MERGE_RUNTIME_CONTRACT_VERSION,
                    "recipe_payload": normalized_contract.model_dump_json(),
                    **({"source_b": dict(source_b)} if source_b else {"adjust_only": True}),
                }
                if source_c is not None:
                    merge_runtime_context["source_c"] = dict(source_c)
                merge_xyz_metadata = {
                    "operation_id": operation_id,
                    "candidate_id": f"C-{index + 1:03d}",
                    "candidate_index": index + 1,
                    "candidate_count": plan.total_count,
                    "axes": [
                        {
                            "target": axis.target,
                            "label": axis.label,
                            "value": str(value),
                            "display": _preset_label(str(value)) if axis.target == "mbw_preset" else str(value),
                        }
                        for axis, value in zip(request.axes, values, strict=True)
                    ],
                    "source_identities": [source.metadata() for source in source_identities],
                    "normalized_recipe": normalized_recipe,
                    "resolved_mbw": {
                        "block_schema": normalized_recipe.get("block_schema"),
                        "block_weights": normalized_recipe.get("block_weights"),
                        "block_weights_alpha": normalized_recipe.get("block_weights_alpha"),
                        "block_weights_beta": normalized_recipe.get("block_weights_beta"),
                    },
                    "calculation": {
                        "mode": normalized_recipe.get("calculation_mode_id"),
                        "option": normalized_recipe.get("calculation_option"),
                        "merge_mode": normalized_recipe.get("merge_mode"),
                        "contract_version": normalized_recipe.get(
                            "calculation_contract_version"
                        ),
                        "parameter_schema_version": normalized_recipe.get(
                            "calculation_parameter_schema_version"
                        ),
                        "parameters": normalized_recipe.get(
                            "calculation_parameters"
                        ),
                        "implementation_revision": normalized_recipe.get(
                            "calculation_implementation_revision"
                        ),
                    },
                    "generation_snapshot": generation_snapshot,
                    "seed": cell_request.seed,
                    "runtime_adapter": "comfy_workflow",
                    "workflow_mapping_id": f"{cell_request.profile}_txt2img",
                    "candidate_state": "partial",
                    "operation_state": "partial",
                }
                key = _render_key(candidate_recipe, normalized_recipe, generation_snapshot)
                primary = rendered.get(key) if key and not request.render_duplicates else None
                if primary is None:
                    generation = _generate(
                        cell_request,
                        "txt2img",
                        merge_runtime_context=merge_runtime_context,
                        comfy_admission_lease_token=lease_token,
                        merge_xyz_metadata=merge_xyz_metadata,
                    )
                else:
                    generation = primary.generation.model_copy(deep=True)
                cell = XYZCellResult(index=index, labels=labels, generation=generation)
                expanded_recipe = expand_dice_recipe(candidate_recipe)
                candidate = _build_candidate_metadata(
                    operation_id=operation_id,
                    index=index,
                    axes=request.axes,
                    values=values,
                    labels=labels,
                    candidate_recipe=expanded_recipe,
                    normalized_recipe=normalized_recipe,
                    source_identities=source_identities,
                    generation_snapshot=generation_snapshot,
                    generation=cell,
                )
                if generation.status != "completed":
                    candidate["candidate_state"] = generation.status
                elif primary is not None:
                    candidate["shared_from"] = primary.candidate["candidate_id"]
                elif key and _candidate_image_paths(generation.output_paths):
                    rendered[key] = cell
                cell.generation.settings["merge_xyz"] = candidate
                cell.generation.settings["merge_candidate"] = candidate
                cell.candidate = candidate
                cells.append(cell)
                if contact_sheet_stager is not None:
                    image_paths = _candidate_image_paths(cell.generation.output_paths)
                    contact_sheet_stager.add_cell(
                        XYZGridCell(
                            labels=labels,
                            image_path=image_paths[0] if image_paths else None,
                            display_id=str(candidate["candidate_id"]),
                        )
                    )
    except BaseException:
        if contact_sheet_stager is not None:
            contact_sheet_stager.close()
        raise
    contact_sheet_path = ""
    if contact_sheet_stager is not None:
        try:
            contact_sheet = contact_sheet_stager.finalize()
            contact_sheet_path = str(contact_sheet) if contact_sheet is not None else ""
            contact_sheet_warning = contact_sheet_stager.warning_code
        finally:
            contact_sheet_stager.close()
    if _uses_effective_axis(request.axes):
        _attach_effective_checks(cells)
    history = HistoryRepository(AppConfig().data_dir / "asteria.db")
    owners = {}
    for cell in cells:
        candidate = cell.candidate
        candidate["operation_state"] = "completed"
        cell.generation.settings["merge_xyz"] = candidate
        # The card and contact sheet carry the label. Preserve the rendered pixels.
        candidate["output_paths"] = cell.generation.output_paths
        if shared := candidate.get("shared_from"):
            original = owners[shared]
            candidate["output_content_hashes"] = original.candidate["output_content_hashes"]
            aliases = original.generation.settings.setdefault("merge_shared_candidates", {})
            aliases[candidate["candidate_id"]] = candidate
            cell.generation.settings["merge_candidate"] = candidate
            continue
        owners[candidate["candidate_id"]] = cell
        _rewrite_merge_xyz_generation_metadata(cell)
        candidate["output_content_hashes"] = _artifact_content_hashes(
            _candidate_image_paths(cell.generation.output_paths)
        )
    for cell in owners.values():
        candidate = cell.candidate
        _write_candidate_sidecars(cell, candidate)
        cell.generation.settings["merge_candidate"] = candidate
        cell.generation.settings["merge_xyz"] = candidate
        _refresh_generation_json_sidecars(cell)
        _update_settings_safely(history, cell.generation.id, cell.generation.settings)
        _update_output_paths_safely(history, cell.generation.id, cell.generation.output_paths)
    operation_status = "completed-with-warnings" if contact_sheet_warning else "completed"
    generation_id, output_paths = _record_xyz_history(
        request=type(
            "_MergeXYZRecord",
            (),
            {
                "base": request.base,
                "axes": request.axes,
                "status": operation_status,
                "warning_code": contact_sheet_warning,
            },
        )(),
        cells=cells,
        contact_sheet_path=contact_sheet_path,
    )
    return XYZPlotResponse(
        id=generation_id,
        status=operation_status,
        profile=request.base.profile,
        axes=request.axes,
        cells=cells,
        contact_sheet_path=contact_sheet_path,
        output_paths=output_paths,
    )


@router.post("/xyz-precheck/estimate", response_model=MergeXYZEstimateResponse)
def estimate_merge_xyz_precheck(request: MergeXYZPrecheckRequest) -> MergeXYZEstimateResponse:
    _validate_merge_xyz_precheck_axes(request)
    data_dir = AppConfig().data_dir
    if request.base.profile != request.recipe.model_family:
        raise HTTPException(status_code=400, detail="xyz_precheck_profile_family_mismatch")
    try:
        initial_contract = normalize_merge_runtime_recipe(request.recipe)
        plan = normalize_merge_xyz_axes(
            request.axes,
            allowed_targets=MERGE_XYZ_CANONICAL_TARGETS,
            uses_beta=_merge_uses_beta(request.recipe),
            merge_type=request.recipe.merge_type,
            model_family=request.recipe.model_family,
        )
        representatives = _validate_merge_xyz_candidate_contracts(request, plan, data_dir)
        source_identities = resolve_merge_xyz_sources(
            request.recipe,
            requires_source_c=initial_contract.requires_source_c,
        )
        preflight_anima_merge_architecture(
            request.recipe,
            {
                identity.role: Path(identity.path)
                for identity in source_identities
            },
        )
    except (MergeExecutionError, MergeRuntimeContractError, MergeXYZValidationError) as exc:
        detail = exc.detail if isinstance(exc, MergeXYZValidationError) else str(exc)
        raise HTTPException(status_code=400, detail=detail) from exc
    return _merge_xyz_estimate_response(request, plan, source_identities, representatives)
