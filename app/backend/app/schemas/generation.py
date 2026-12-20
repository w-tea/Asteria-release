import hashlib
import json
from typing import Any, ClassVar, Literal

from pydantic import BaseModel, Field, computed_field, field_validator, model_serializer, model_validator

from app.schemas.common import LoraSelection
from app.schemas.hybrid import HybridCurve, HybridSettings
from app.schemas.image_edit import ImageEditLineage
from app.schemas.media import MediaArtifact, MediaKind
from app.schemas.prompt_input import PromptInput, TargetPromptContent
from app.schemas.prompt_choices import PromptChoicePins
from app.schemas.prompt_layout import PromptLayout
from app.schemas.remaster import PrimaryOutput, RemasterResponse, RemasterSettingsInput
from app.services.controlnet_mode import ControlNetMode
from app.services.spatial_prompt_contract import validate_spatial_prompt_contract


def initial_ssg_strength(profile: str) -> float:
    return 0.15 if profile in {"anima", "moss_image", "krea2", "flux1", "flux2"} else 3.0


def initial_rega_window(profile: str) -> float:
    return {"anima": 0.04, "moss_image": 0.04, "krea2": 0.04, "flux1": 13/28, "flux2": 0.5}.get(profile, 0.52)


def initial_rega_gain(profile: str) -> float:
    return 5.0 if profile in {"flux1", "flux2", "moss_image", "krea2"} else 10.0


class AdvancedStyleSelection(BaseModel):
    id: str = ""
    group: str = ""
    name: str = ""
    prompt: str = ""
    negative: str = ""
    source_type: str = "style"
    selected_from_group: str = ""
    selection_seed: int | None = None
    order: int = 0


class ControlNetUnit(BaseModel):
    enabled: bool = False
    model: str = ""
    control_type: Literal['depth', 'color'] = 'depth'
    preprocessor: str = "none"
    image_path: str = ""
    weight: float = Field(default=1.0, allow_inf_nan=False)
    guidance_start: float = Field(default=0.0, ge=0, le=1)
    guidance_end: float = Field(default=1.0, ge=0, le=1)
    control_mode: ControlNetMode = "Balanced"
    resize_mode: str = "Crop and Resize"
    pixel_perfect: bool = False


class AnimaRegionalPrompt(BaseModel):
    color: str = Field(pattern=r"^#[0-9A-Fa-f]{6}$")
    prompt: str = Field(min_length=1, max_length=4000)


class AnimaLLLiteUnit(BaseModel):
    enabled: bool = False
    model: str = ""
    image_path: str = ""
    mask_image_path: str = ""
    strength: float = Field(default=1.0, allow_inf_nan=False)
    guidance_start: float = Field(default=0.0, ge=0, le=1)
    guidance_end: float = Field(default=0.45, ge=0, le=1)
    preserve_wrapper: bool = True
    regional_prompts: list[AnimaRegionalPrompt] = Field(default_factory=list, max_length=8)

    @model_validator(mode="after")
    def validate_regional_prompt_colors(self):
        colors = [region.color.lower() for region in self.regional_prompts]
        if len(colors) != len(set(colors)):
            raise ValueError("regional prompt colors must be unique")
        return self


class DetailerUnit(BaseModel):
    enabled: bool = False
    detector: str = "face_yolo"
    prompt: str = ""
    negative_prompt: str = ""
    confidence: float = Field(default=0.3, ge=0, le=1)
    mask_blur: int = Field(default=4, ge=0)
    denoising_strength: float = Field(default=0.4, ge=0, le=1)
    inpaint_only_masked: bool = True
    guide_size: int = Field(default=512, ge=1)
    max_size: int = Field(default=1024, ge=1)
    bbox_dilation: int = 10
    bbox_crop_factor: float = Field(default=3.0, gt=0, allow_inf_nan=False)
    steps: int = Field(default=0, ge=0)
    cfg_scale: float = Field(default=0.0, allow_inf_nan=False)
    sampler: str = ""
    scheduler: str = ""


PromptSyntaxFeature = Literal[
    "token_weight",
    "scheduled_switch",
    "alternating_switch",
    "conditioning_and",
    "conditioning_break",
]
PromptSyntaxOperation = Literal[
    "identity",
    "token_weight",
    "scheduled_switch",
    "alternating_switch",
    "conditioning_and",
    "conditioning_break",
]


class PromptSyntaxSegmentRecord(BaseModel):
    text: str
    weight: str = "1"
    start: str | None = None
    end: str | None = None
    assignment: Literal["A", "B"] | None = None


class PromptSyntaxPlanRecord(BaseModel):
    schema_version: Literal["asteria.prompt-plan.v1"]
    parser_generation: Literal["asteria-prompt-v1"]
    profile_id: str
    operation: PromptSyntaxOperation
    enabled_features: list[PromptSyntaxFeature] = Field(default_factory=list)
    segments: list[PromptSyntaxSegmentRecord] = Field(min_length=1)


class PromptSyntaxPassPlanRecord(BaseModel):
    schema_version: Literal["asteria.prompt-pass.v1"]
    node_contract_revision: Literal["asteria.prompt.step-schedule.v1"]
    profile_id: str
    pass_id: Literal["base", "hires"]
    steps: int = Field(ge=1)
    sampler: str
    scheduler: str
    denoise: float = Field(ge=0, le=1)
    positive_plan_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    negative_plan_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    alternating_assignments: dict[
        Literal["positive", "negative"],
        list[Literal["A", "B"]],
    ] = Field(default_factory=dict)


class PromptSyntaxGenerationRecord(BaseModel):
    schema_version: Literal["asteria.prompt-generation.v1"]
    parser_generation: Literal["asteria-prompt-v1"]
    profile_id: str
    raw_prompt: str
    raw_negative_prompt: str
    expanded_prompt: str
    expanded_negative_prompt: str
    semantic_plans: dict[
        Literal["positive", "negative", "hires_positive", "hires_negative"],
        PromptSyntaxPlanRecord,
    ]
    semantic_hashes: dict[
        Literal["positive", "negative", "hires_positive", "hires_negative"],
        str,
    ]
    pass_plans: dict[Literal["base", "hires"], PromptSyntaxPassPlanRecord]
    pass_plan_hashes: dict[Literal["base", "hires"], str]

    @model_validator(mode="after")
    def validate_prompt_syntax_record(self):
        if set(self.semantic_hashes) != set(self.semantic_plans):
            raise ValueError("prompt syntax semantic hashes must match semantic plans")
        if set(self.pass_plan_hashes) != set(self.pass_plans):
            raise ValueError("prompt syntax pass hashes must match pass plans")
        if any(plan.profile_id != self.profile_id for plan in self.semantic_plans.values()):
            raise ValueError("prompt syntax semantic plan profile must match the generation profile")
        if any(plan.profile_id != self.profile_id for plan in self.pass_plans.values()):
            raise ValueError("prompt syntax pass profile must match the generation profile")
        for key, plan in self.semantic_plans.items():
            if self.semantic_hashes[key] != _prompt_record_sha256(plan.model_dump(mode="json")):
                raise ValueError("prompt syntax semantic hash does not match its plan")
        for key, plan in self.pass_plans.items():
            if self.pass_plan_hashes[key] != _prompt_record_sha256(plan.model_dump(mode="json")):
                raise ValueError("prompt syntax pass hash does not match its plan")
        return self


def _prompt_record_sha256(payload: dict[str, Any]) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class Txt2ImgRequest(BaseModel):
    image_check_enabled: bool | None = Field(default=None, strict=True)
    _spatial_generation_mode: ClassVar[Literal["txt2img", "img2img", "inpaint"]] = "txt2img"

    profile: str = "sdxl"
    runtime: str | None = None
    prompt: str
    prompt_input: PromptInput | None = None
    prompt_pins: PromptChoicePins | None = None
    prompt_layout: PromptLayout | None = None
    negative_prompt: str = ""
    steps: int = Field(default=30, ge=1)
    cfg_scale: float = Field(default=6.5, allow_inf_nan=False)
    distilled_cfg_scale: float = Field(default=3.5, allow_inf_nan=False)
    flux_true_cfg: float = Field(default=1.0, allow_inf_nan=False)
    seed: int = -1
    subseed: int = -1
    subseed_strength: float = Field(default=0.0, ge=0, le=1)
    seed_resize_from_w: int = Field(default=0, ge=0)
    seed_resize_from_h: int = Field(default=0, ge=0)
    width: int = Field(default=832, ge=1)
    height: int = Field(default=1216, ge=1)
    batch_size: int = Field(default=1, ge=1)
    batch_count: int = Field(default=1, ge=1)
    sampler: str = "Euler a"
    hybrid: HybridSettings | None = None
    scheduler: str = "Automatic"
    restore_faces: bool = False
    tiling: bool = False
    vae: str = "Automatic"
    clip_skip: int = Field(default=2, ge=1)
    freeu_enabled: bool = False
    freeu_b1: float = Field(default=1.3, allow_inf_nan=False)
    freeu_b2: float = Field(default=1.4, allow_inf_nan=False)
    freeu_s1: float = Field(default=0.9, allow_inf_nan=False)
    freeu_s2: float = Field(default=0.2, allow_inf_nan=False)
    sag_enabled: bool = False
    apg_enabled: bool = False
    apg_eta: float = Field(default=0.0, allow_inf_nan=False)
    apg_norm_threshold: float = Field(default=0.0, ge=0, allow_inf_nan=False)
    apg_momentum: float = Field(default=0.0, allow_inf_nan=False)
    ssg_enabled: bool = False
    ssg_strength: float = Field(default_factory=lambda values: initial_ssg_strength(values["profile"]), allow_inf_nan=False)
    ssg_ratio: float = Field(default=.2, ge=0, le=1, allow_inf_nan=False)
    rega_enabled: bool = False
    rega_gain: float = Field(default_factory=lambda values: initial_rega_gain(values["profile"]), allow_inf_nan=False)
    rega_window: float = Field(default_factory=lambda values: initial_rega_window(values["profile"]), ge=0, le=1, allow_inf_nan=False)
    sag_scale: float = Field(default=0.5, allow_inf_nan=False)
    sag_blur_sigma: float = Field(default=2.0, allow_inf_nan=False)
    refiner_enabled: bool = True
    refiner_checkpoint: str = ""
    refiner_switch_at: float = Field(default=0.8, ge=0, le=1)
    hires_enabled: bool = True
    hires_denoising_strength: float = Field(default=0.38, ge=0, le=1)
    hires_scale: float = Field(default=2.0, gt=0, allow_inf_nan=False)
    hires_steps: int = Field(default=18, ge=0)
    hires_resize_width: int = Field(default=0, ge=0)
    hires_resize_height: int = Field(default=0, ge=0)
    hires_upscaler: str = "R-ESGAN4x"
    hires_checkpoint: str = "Use same checkpoint"
    hires_sampler: str = "Use same sampler"
    hires_scheduler: str = "Use same scheduler"
    hires_prompt: str = ""
    hires_negative_prompt: str = ""
    hires_cfg_scale: float = Field(default=0.0, allow_inf_nan=False)
    hires_distilled_cfg_scale: float = Field(default=0.0, allow_inf_nan=False)
    hires_keep_first_pass: bool = False
    record_enhancement_stages: bool = False
    color_mura_enabled: bool = False
    color_mura_strength: Literal["weak", "medium", "strong"] = "medium"
    record_making_video: bool = False
    record_branch_step: int | None = Field(default=None, ge=1, strict=True)
    record_word_masks: bool = False
    branch_source_id: int | None = Field(default=None, ge=1, strict=True)
    hires_noise_mode: str = ""
    topaz_enabled: bool = False
    topaz_lighting: bool = False
    topaz_color: bool = False
    topaz_sharpen: bool = False
    topaz_denoise: bool = False
    topaz_override: bool = False
    topaz_show_settings: bool = False
    topaz_png_compression: int = Field(default=2, ge=0, le=10)
    topaz_upscale_model: str = "Graphics"
    topaz_upscale_scale: int = Field(default=2, ge=1, le=8)
    advanced_styles: list[AdvancedStyleSelection] = Field(default_factory=list)
    loras: list[LoraSelection] = Field(default_factory=list)
    controlnet_units: list[ControlNetUnit] = Field(default_factory=list)
    anima_lllite_units: list[AnimaLLLiteUnit] = Field(default_factory=list)
    anima_qwen35_adapter_strength: float = Field(default=1.0, allow_inf_nan=False)
    anima_qwen35_negative_adapter_strength: float = Field(default=0.0, allow_inf_nan=False)
    detailer_units: list[DetailerUnit] = Field(default_factory=list)
    model_slot_overrides: dict[str, str] = Field(default_factory=dict)
    remaster: RemasterSettingsInput = Field(default_factory=RemasterSettingsInput)

    @model_validator(mode="before")
    @classmethod
    def apply_profile_scheduler_default(cls, data):
        if not isinstance(data, dict):
            return data
        unknown_spatial_fields = {
            key
            for key in data
            if key not in cls.model_fields
            and isinstance(key, str)
            and (key.startswith("prompt_lay") or key.startswith("spatial_"))
        }
        if unknown_spatial_fields:
            fields = ", ".join(sorted(unknown_spatial_fields))
            raise ValueError(f"unknown spatial generation field: {fields}")
        if data.get("profile", "sdxl") == "flux2" and "scheduler" not in data:
            return {**data, "scheduler": "Flux2"}
        from app.services.comfy_native_image_families import (
            NATIVE_IMAGE_COMMON_DEFAULTS, NATIVE_IMAGE_DEFAULTS,
        )
        profile = data.get("profile")
        native_defaults = NATIVE_IMAGE_DEFAULTS.get(profile) if isinstance(profile, str) else None
        if native_defaults is not None:
            return {**NATIVE_IMAGE_COMMON_DEFAULTS, **native_defaults, **data}
        return data

    @model_validator(mode="after")
    def validate_prompt_input_contract(self):
        sections = self.prompt_input.sections if self.prompt_input is not None else ()
        if self.prompt_layout is not None or any(
            isinstance(getattr(section, "content", None), TargetPromptContent)
            for section in (sections or ())
        ):
            raise ValueError("spatial_prompt_not_in_release")
        validate_spatial_prompt_contract(
            self.prompt,
            self.prompt_input,
            self.prompt_layout,
            self._spatial_generation_mode,
        )
        return self


class Img2ImgRequest(Txt2ImgRequest):
    _spatial_generation_mode: ClassVar[Literal["img2img"]] = "img2img"

    hires_enabled: bool = False
    init_image_path: str = Field(min_length=1)
    denoising_strength: float = Field(default=0.55, ge=0, le=1)
    image_edit_lineage: ImageEditLineage | None = None

    @model_validator(mode="after")
    def validate_image_edit_lineage_current_path(self):
        if self.image_edit_lineage and self.image_edit_lineage.current.path != self.init_image_path:
            raise ValueError("image edit lineage current path must match init_image_path")
        return self


class InpaintRequest(Img2ImgRequest):
    _spatial_generation_mode: ClassVar[Literal["inpaint"]] = "inpaint"

    mask_image_path: str = Field(min_length=1)
    mask_blur: int = Field(default=4, ge=0)
    masked_content: str = "original"
    inpaint_area: str = "whole_picture"


class GenerationResponse(BaseModel):
    id: int
    status: str
    profile: str
    prompt: str
    expanded_prompt: str
    negative_prompt: str
    settings: dict
    model_slots: dict[str, str]
    loras: list[LoraSelection]
    embeddings: list[str]
    output_paths: list[str]
    media_kind: MediaKind = "image"
    artifacts: list[MediaArtifact] = Field(default_factory=list)
    primary_outputs: list[PrimaryOutput] = Field(default_factory=list)
    remasters: list[RemasterResponse] = Field(default_factory=list)


class XYZAxis(BaseModel):
    target: str
    values: list[str] = Field(min_length=1, max_length=16)
    label: str = ""
    hybrid_curves: dict[str, HybridCurve] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_curves(self):
        if self.target.strip().lower() == "hybrid_curve":
            if not self.values or set(self.values) != self.hybrid_curves.keys() or any(
                not name or name != name.strip() for name in self.values
            ):
                raise ValueError("Provide a curve snapshot for each Hybrid axis value")
        elif self.hybrid_curves:
            raise ValueError("Curve snapshots require a hybrid_curve axis")
        return self

    @model_serializer(mode="wrap")
    def serialize_axis(self, handler):
        # Keep existing saved groups (including their comparison fingerprints) compatible.
        data = handler(self)
        if not self.hybrid_curves:
            data.pop("hybrid_curves", None)
        return data


def resolve_xyz_hybrid(cell: Txt2ImgRequest, axes: list[XYZAxis], values: tuple[str, ...]) -> bool:
    """Resolve after *all* sampler overrides. Do not fingerprint an inactive curve."""
    active = (
        cell.sampler == "Asteria Hybrid"
        or (cell.hires_enabled and cell.hires_sampler == "Asteria Hybrid")
        or any(unit.enabled and unit.sampler == "Asteria Hybrid" for unit in cell.detailer_units)
    )
    if not active:
        cell.hybrid = None
        return False
    for axis, value in zip(axes, values, strict=True):
        if axis.hybrid_curves:
            cell.hybrid = (cell.hybrid or HybridSettings()).model_copy(
                update={"curve": axis.hybrid_curves[value].model_copy(deep=True)}
            )
    return True


class XYZPlotRequest(BaseModel):
    mode: Literal["txt2img", "img2img", "inpaint"] = "txt2img"
    base: Txt2ImgRequest | Img2ImgRequest | InpaintRequest
    axes: list[XYZAxis] = Field(min_length=1, max_length=3)
    contact_sheet: bool = True

    @model_validator(mode="before")
    @classmethod
    def validate_base_for_mode(cls, data):
        if not isinstance(data, dict):
            return data
        mode = data.get("mode", "txt2img")
        request_type = {
            "txt2img": Txt2ImgRequest,
            "img2img": Img2ImgRequest,
            "inpaint": InpaintRequest,
        }.get(mode)
        if request_type is None:
            return data
        return {**data, "base": request_type.model_validate(data.get("base", {}))}


class XYZCellResult(BaseModel):
    index: int
    labels: dict[str, str]
    generation: GenerationResponse
    candidate: dict[str, Any] = Field(default_factory=dict)


class XYZPlotResponse(BaseModel):
    id: int
    status: str
    profile: str
    axes: list[XYZAxis]
    cells: list[XYZCellResult]
    contact_sheet_path: str = ""
    output_paths: list[str]


class VideoSequenceHistorySegment(BaseModel):
    segment_id: str
    ordinal: int = Field(ge=0)
    accepted_revision: int | None = Field(default=None, ge=1)
    generation_id: int | None = Field(default=None, ge=1)
    artifact_id: str
    prompt: str
    context_method: Literal["direct_context", "reference_continuation"] | None = None
    available: bool = False


class VideoSequenceHistoryArtifact(VideoSequenceHistorySegment):
    state: Literal["history", "invalidated"]


class VideoSequenceHistoryDetails(BaseModel):
    schema_version: Literal["asteria.video.sequence.history.v1"] = "asteria.video.sequence.history.v1"
    sequence_id: str
    sequence_revision: int | None = Field(default=None, ge=1)
    active_chain_revision: int | None = Field(default=None, ge=1)
    edit_chain_revision: int | None = Field(default=None, ge=1)
    accepted_clips_known: bool = True
    assembly_revision: int = Field(ge=0)
    status: Literal[
        "draft",
        "generating",
        "review",
        "ready_to_continue",
        "assembling",
        "completed",
        "failed",
        "interrupted",
    ]
    assembled_generation_id: int = Field(ge=1)
    assembled_artifact_id: str | None = None
    sidecar_artifact_ids: list[str] = Field(default_factory=list)
    accepted_segments: list[VideoSequenceHistorySegment] = Field(default_factory=list)
    historical_artifacts: list[VideoSequenceHistoryArtifact] = Field(default_factory=list)


class GenerationHistoryItem(BaseModel):
    id: int
    status: str
    profile: str
    prompt: str
    expanded_prompt: str
    negative_prompt: str
    settings: dict
    model_slots: dict[str, str]
    loras: list[LoraSelection]
    embeddings: list[str]
    output_paths: list[str]
    media_kind: MediaKind = "image"
    artifacts: list[MediaArtifact] = Field(default_factory=list)
    video_sequence: VideoSequenceHistoryDetails | None = None
    rating: int = 0
    favorite: bool = False
    tags: list[str] = Field(default_factory=list)
    generated_tags: list[str] = Field(default_factory=list)
    notes: str = ""
    folder_id: int | None = None
    folder_name: str | None = None
    created_at: str

    @computed_field
    @property
    def seed_decimal(self) -> str | None:
        # Preserve a saved 64-bit Music seed across JSON/JavaScript without rewriting history.
        snapshot = self.settings.get('request_snapshot')
        if self.media_kind != 'audio' or not isinstance(snapshot, dict):
            return None
        seed = snapshot.get('seed')
        return str(seed) if type(seed) is int and -1 <= seed <= 9223372036854775807 else None


class GenerationHistoryResponse(BaseModel):
    items: list[GenerationHistoryItem]
    next_cursor: str | None = None
    has_more: bool = False


class GenerationTagCatalogResponse(BaseModel):
    tags: list[str] = Field(default_factory=list)
    generated_tags: list[str] = Field(default_factory=list)


class LibraryCurationFields(BaseModel):
    rating: int | None = Field(default=None, ge=0, le=5)
    favorite: bool | None = None
    tags: list[str] | None = None
    notes: str | None = None
    folder_id: int | None = None


MAX_LIBRARY_BULK_ITEMS = 500


class LibraryBulkCurationFields(BaseModel):
    rating: int | None = Field(default=None, ge=0, le=5)
    favorite: bool | None = None
    tags_add: list[str] = Field(default_factory=list, max_length=100)
    tags_remove: list[str] = Field(default_factory=list, max_length=100)
    folder_id: int | None = None

    @field_validator('tags_add', 'tags_remove')
    @classmethod
    def normalize_bulk_tags(cls, values: list[str]) -> list[str]:
        normalized = [' '.join(str(value).strip().split()) for value in values]
        if any(len(value) > 120 for value in normalized):
            raise ValueError('bulk tag entries must be 120 characters or fewer')
        return normalized


class GenerationFolderItem(BaseModel):
    id: int | None = None
    name: str
    system_key: str | None = None
    created_at: str = ""
    item_count: int = 0


class GenerationFolderResponse(BaseModel):
    items: list[GenerationFolderItem]
