"""Compare the selected Merge XYZ cell with a render of its promoted checkpoint."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from PIL import Image

from app.schemas.generation import Txt2ImgRequest
from app.services.history import HistoryRepository
from app.services.merge_recipes import MergeRun
from app.services.model_fingerprints import ModelFingerprintService


def checkpoint_slot(row: dict) -> str:
    return "checkpoint" if row["profile"] == "sdxl" else "diffusion_model"


def replay_request(row: dict, output_path: str) -> Txt2ImgRequest:
    settings = row["settings"]
    candidate = settings["merge_candidate"]
    snapshot = candidate.get("generation_snapshot") or settings["request_snapshot"]
    slots = {**snapshot.get("model_slot_overrides", {}), **row["model_slots"]}
    slots[checkpoint_slot(row)] = output_path
    # Do not inherit a new global VAE when the candidate used its embedded one.
    if row["profile"] == "sdxl" and not slots.get("vae"):
        slots["vae"] = "automatic"
    values = dict(snapshot, model_slot_overrides=slots, seed=settings["seed"])
    recorded = settings.get("request_snapshot") or {}
    if "image_check_enabled" in recorded:
        values["image_check_enabled"] = recorded["image_check_enabled"]
    trace = settings.get("prompt_choice_trace") or {}
    if trace.get("choices"):
        values["prompt_pins"] = {
            "prompt_hash": trace["prompt_hash"],
            "items": [{k: choice[k] for k in ("choice_id", "options_hash", "option_index")}
                      for choice in trace["choices"]],
        }
    return Txt2ImgRequest.model_validate(values)


def _conditions(row: dict) -> dict[str, Any]:
    settings = row["settings"]
    result = dict(settings.get("request_snapshot") or {})
    # History omits unset fields; the candidate carries a complete pre-adapter request.
    # Preserve unknown legacy fields rather than treating them as a match.
    try:
        result.update(Txt2ImgRequest.model_validate(result).model_dump(mode="json"))
    except ValueError:
        pass
    for key in ("prompt_pins", "model_slot_overrides", "prompt_input", "advanced_styles"):
        result.pop(key, None)
    for key in ("seed", "steps", "cfg_scale", "width", "height", "sampler", "scheduler", "clip_skip",
                "hires_enabled", "refiner_enabled", "generated_seeds", "subseed"):
        if key in settings:
            result[key] = settings[key]
    result.update(profile=row["profile"], prompt=row["expanded_prompt"], negative_prompt=row["negative_prompt"],
                  loras=row["loras"], embeddings=row["embeddings"],
                  model_slots={k: v for k, v in row["model_slots"].items() if k != checkpoint_slot(row) and v})
    if not (result.get("refiner_checkpoint") or result["model_slots"].get("refiner")):
        result.pop("refiner_enabled", None)
        result.pop("refiner_switch_at", None)
    if not (result.get("remaster") or {}).get("enabled"):
        result.pop("remaster", None)
    return result


def differences(a: dict, b: dict) -> list[str]:
    left, right = _conditions(a), _conditions(b)
    return sorted(k for k in left.keys() | right.keys() if left.get(k) != right.get(k))


def check_model(run: MergeRun, service: ModelFingerprintService) -> None:
    path = Path(run.output_path)
    if not path.is_file():
        raise FileNotFoundError(run.output_path)
    expected = run.output_content_hash.get("value")
    if expected and service.strong_hash(path) != expected:
        raise ValueError("merge_comparison_model_changed")


def existing_render(history: HistoryRepository, run: MergeRun, candidate: dict,
                    service: ModelFingerprintService) -> dict | None:
    # Explicit pairs remain viewable even after the checkpoint has been moved.
    linked = history.merge_comparison(run.id)
    if linked:
        return linked
    slot = checkpoint_slot(candidate)
    for row in history.renders_for_checkpoint(slot, run.output_path):
        settings = row["settings"]
        if (settings.get("merge_xyz") or settings.get("merge_comparison")
                or not settings.get("request_snapshot") or differences(candidate, row)):
            continue
        for ref in settings.get("model_reference_snapshots", []):
            if ref.get("slot_id") != slot or not ref.get("fingerprint_value"):
                continue
            try:
                actual = service.fast_fingerprint(
                    Path(run.output_path), root_id=ref["root_id"], model_type=ref["model_type"],
                    relative_path=ref["normalized_relative_path"],
                )
                if ref["fingerprint_value"] == actual.value:
                    check_model(run, service)
                    return row
            except (KeyError, OSError, ValueError):
                continue
    return None


def _image(row: dict, index: int) -> dict:
    # Never compact missing entries: a different batch member is not a substitute.
    paths = [p for p in row["output_paths"] if Path(p).suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}
             and ".effective-diff" not in Path(p).stem]
    result = dict(id=row["id"], count=len(paths), missing=True, path="", seed=str(row["settings"].get("seed", "")))
    seeds = row["settings"].get("generated_seeds") or []
    if index < len(seeds):
        result["seed"] = str(seeds[index])
    manifest = row["settings"].get("primary_outputs")
    if isinstance(manifest, list) and manifest:
        entries = [p for p in manifest if isinstance(p, dict) and type(p.get("output_index")) is int]
        result["count"] = max((p["output_index"] + 1 for p in entries), default=0)
        matches = [p for p in entries if p["output_index"] == index and p.get("path") in paths]
        if len(matches) != 1:
            return result
        path = Path(matches[0]["path"])
        if matches[0].get("seed") is not None:
            result["seed"] = str(matches[0]["seed"])
    elif index < len(paths):
        path = Path(paths[index])
    else:
        return result
    try:
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
            stream.seek(0)
            with Image.open(stream) as image:
                size = image.size
                pixels = hashlib.sha256(image.convert("RGBA").tobytes()).hexdigest()
                lossless = image.format == "PNG"
    except (OSError, ValueError, Image.DecompressionBombError):
        return result
    return dict(result, missing=False, path=str(path), width=size[0], height=size[1],
                file_hash=digest, pixel_hash=pixels, png=lossless)


def describe_pair(candidate: dict, saved: dict | None, index: int = 0) -> dict:
    meta = candidate["settings"]["merge_candidate"]
    left = _image(candidate, index)
    right = _image(saved, index) if saved else None
    files = pixels = None
    reason = ""
    if left["missing"] or (right and right["missing"]):
        reason = "missing"
    elif right:
        files = left["file_hash"] == right["file_hash"]
        recorded = {v.get("path"): v.get("value") for v in meta.get("output_content_hashes", [])}
        if meta.get("image_label_mode") != "display_only" or not left["png"] or not right["png"]:
            reason = "legacy"
        elif recorded.get(left["path"]) != left["file_hash"]:
            reason = "unverified"
        elif (left["width"], left["height"]) != (right["width"], right["height"]):
            reason = "size"
        else:
            pixels = left["pixel_hash"] == right["pixel_hash"]
    return dict(candidate=left, saved=right, files_equal=files, pixels_equal=pixels, reason=reason,
                differences=differences(candidate, saved) if saved else [])
