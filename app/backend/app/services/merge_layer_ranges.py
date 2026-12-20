"""Position predictions for tensor merges; counts are not measured weight changes."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
from math import prod
from pathlib import Path
import re

from safetensors import safe_open

from app.services.model_fingerprints import ModelFingerprintService
from app.services.merge_recipes import (
    BLOCK_SCHEMAS,
    MergeRecipe,
    MergeRun,
    _parse_elemental_rules,
    _source,
    expand_dice_recipe,
    _block_id_for_key,
    _block_weight_for_key,
    _checkpoint_key_aliases,
    _should_merge_key,
)


@dataclass(frozen=True)
class Replacement:
    shape: tuple[int, ...]
    axis: int
    intervals: tuple[tuple[int, int], ...]

    @property
    def width(self) -> int:
        return sum(end - start for start, end in self.intervals)

    @property
    def elements(self) -> int:
        return self.width * prod(self.shape[:self.axis] + self.shape[self.axis + 1:])


@dataclass(frozen=True)
class Coverage:
    remaining: int
    overlap: int
    added: int

    @property
    def remaining_fraction(self) -> float | None:
        previous = self.remaining + self.overlap
        return self.remaining / previous if previous else None


def replacement(
    shape: tuple[int, ...], alpha: float, beta: float, *, second_axis: bool = False,
) -> Replacement:
    """Mirror the two production slice kernels without reading or allocating weights."""
    axis = 1 if second_axis and len(shape) > 1 and shape[1] > 100 else 0
    if not shape or 0 in shape:
        return Replacement(shape, axis, ())
    size = shape[axis]

    def index(ratio: float) -> int:
        return max(0, min(size, int(size * ratio)))

    total = alpha + beta
    start, end = (index(beta), index(total)) if total <= 1 else (index(total - 1), index(beta))
    # Even on wraparound, the engines preserve A when the integer gap collapses.
    if start >= end:
        return Replacement(shape, axis, ())
    spans = ((start, end),) if total <= 1 else ((0, start), (end, size))
    return Replacement(shape, axis, tuple((lo, hi) for lo, hi in spans if lo < hi))


def compare(previous: Replacement, current: Replacement) -> Coverage | None:
    """Both ranges must refer to the same key in the same coordinate system."""
    if previous.shape != current.shape:
        return None
    shape = previous.shape
    if previous.axis == current.axis:
        width = sum(
            max(0, min(b, d) - max(a, c))
            for a, b in previous.intervals for c, d in current.intervals
        )
        axis = previous.axis
        overlap = width * prod(shape[:axis] + shape[axis + 1:])
    else:
        # Distinct axes form a rectangle, repeated over every trailing dimension.
        overlap = previous.width * current.width * prod(shape[2:])
    return Coverage(previous.elements - overlap, overlap, current.elements - overlap)


def plan_for_checkpoint(
    recipe: MergeRecipe, a: Path, b: Path,
) -> dict[str, Replacement] | None:
    """Use resolved checkpoint inputs and an already expanded recipe, before Adjust.

    The original offset order matters even for keys omitted by the block filter:
    random elemental weights use indices in the full input, not in the selection.
    """
    mode = recipe.normalized_calc_mode()
    if recipe.merge_type != "checkpoint" or mode not in {"tensor", "tensor2"}:
        return None
    plan = {}
    with safe_open(a, framework="pt", device="cpu") as base, safe_open(b, framework="pt", device="cpu") as source:
        names = set(source.keys())
        for index, key in enumerate(base.offset_keys()):
            meta = base.get_slice(key)
            shape = tuple(meta.get_shape())
            other = next((name for name in _checkpoint_key_aliases(key) if name in names), None)
            if (other is None or not _should_merge_key(recipe, key)
                    or not meta.get_dtype().startswith(("F", "BF"))
                    or not any(part in key.lower() for part in ("weight", "bias"))):
                plan[key] = Replacement(shape, 0, ())
                continue
            if tuple(source.get_slice(other).get_shape()) != shape:
                return None
            alpha = _block_weight_for_key(
                recipe, key, recipe.block_weights_alpha or recipe.block_weights, recipe.alpha, index,
            )
            beta = _block_weight_for_key(recipe, key, recipe.block_weights_beta, recipe.beta, index)
            plan[key] = replacement(shape, alpha, beta, second_axis=mode == "tensor2")
    return plan


def compare_plans(
    previous: dict[str, Replacement] | None, current: dict[str, Replacement] | None,
    output: dict[str, object], source_a: dict[str, object],
) -> dict[str, Coverage | None] | None:
    """Match a saved output against the inspected A fingerprint, never its path."""
    if previous is None or current is None:
        return None
    if not _same_file(output, source_a):
        return None
    return {
        key: compare(previous[key], current[key]) if key in previous and key in current else None
        for key in dict.fromkeys((*previous, *current))
    }


@dataclass(frozen=True)
class BlockSummary:
    known: Coverage
    unmatched: tuple[str, ...]


def summarize_blocks(changes: dict[str, Coverage | None], schema: str) -> dict[str, BlockSummary]:
    """Weight positions by element count, not by number of keys or tensor widths."""
    groups: dict[str, list[str]] = defaultdict(list)
    for key in changes:
        groups[_block_id_for_key(key, schema)].append(key)
    blocks = {}
    for block, keys in groups.items():
        known = [row for key in keys if (row := changes[key]) is not None]
        blocks[block] = BlockSummary(
            Coverage(
                sum(row.remaining for row in known),
                sum(row.overlap for row in known),
                sum(row.added for row in known),
            ),
            tuple(key for key in keys if changes[key] is None),
        )
    return blocks


def _same_file(output: dict, source_a: dict) -> bool:
    digest, size = output.get("value"), output.get("file_size")
    return bool(source_a.get("role") == "A" and source_a.get("algorithm") == output.get("algorithm") == "sha256"
                and type(size) is int and size > 0 and source_a.get("file_size") == size
                and isinstance(digest, str) and re.fullmatch("[0-9a-f]{64}", digest)
                and source_a.get("value") == digest)


def _matched(run: MergeRun, fingerprint: dict) -> bool:
    return bool(run.status == "completed" and run.output_path and
                _same_file(run.output_content_hash or {}, fingerprint))


def _saved_plan(run: MergeRun, hashes: ModelFingerprintService):
    # The normalized recipe already contains the expanded Dice values.
    recipe = MergeRecipe.model_validate(run.normalized_recipe)
    expected = {f["role"]: f for f in run.source_fingerprints}
    if recipe.merge_type != "checkpoint" or recipe.normalized_calc_mode() not in {"tensor", "tensor2"}:
        return None
    for role in ("A", "B"):
        path = _source(recipe, role)
        stamp = expected.get(role, {})
        if stamp.get("file_size") != path.stat().st_size or hashes.strong_hash(path) != stamp.get("value"):
            return None
    return plan_for_checkpoint(recipe, _source(recipe, "A"), _source(recipe, "B"))


def _measure(a: Path, result: Path, schema: str) -> dict[str, dict]:
    """Compare actual stored numbers, including effects outside the predicted slices."""
    import torch

    totals = defaultdict(lambda: {"changed": 0, "compared": 0, "skipped": 0})
    with safe_open(a, framework="pt", device="cpu") as before, safe_open(result, framework="pt", device="cpu") as after:
        names = set(after.keys())
        for key in before.offset_keys():
            row = totals[_block_id_for_key(key, schema)]
            if key not in names or before.get_slice(key).get_shape() != after.get_slice(key).get_shape():
                row["skipped"] += 1
                continue
            left, right = before.get_tensor(key), after.get_tensor(key)
            if left.is_floating_point() and right.is_floating_point():
                # FP16/BF16 and float8 embed exactly into FP32; do not round FP64 down.
                dtype = torch.float64 if torch.float64 in (left.dtype, right.dtype) else torch.float32
                left, right = left.to(dtype), right.to(dtype)
            different = left != right
            if left.is_floating_point() and right.is_floating_point():
                # An unchanged NaN is not evidence of a write. NaN ↔ a number still counts.
                different.logical_and_((left.isnan() & right.isnan()).logical_not_())
            row["changed"] += int(different.count_nonzero())
            row["compared"] += left.numel()
    return totals


def _layers(previous, current, changes, schema):
    # Expose each distinct geometry. Never paint a mean interval over disjoint keys.
    groups = defaultdict(dict)
    for name, counts in changes.items():
        if counts is None or not (counts.remaining or counts.overlap or counts.added):
            continue
        old, new = previous[name], current[name]
        block = _block_id_for_key(name, schema)
        group = groups[block].setdefault((old, new), {
            "old": asdict(old), "new": asdict(new), "example": name, "count": 0,
        })
        group["count"] += 1
    totals = summarize_blocks(changes, schema)
    order = list(BLOCK_SCHEMAS[schema])
    rows = []
    for block in dict.fromkeys([*order, *totals]):
        if block not in totals:
            continue
        summary = totals[block]
        # Prefer a representative with prior replacements when possible.
        entries = sorted(groups[block].items(), key=lambda x: x[0][0].elements * x[1]["count"], reverse=True)
        rows.append({"block": block, **asdict(summary.known), "unmatched": len(summary.unmatched),
                     "groups": [entry for _, entry in entries]})
    return rows


def layer_report(
    recipe: MergeRecipe, runs: list[MergeRun], hashes: ModelFingerprintService,
    *, previous_id: str = "", saved_id: str = "",
) -> dict:
    """A read-only comparison: the chosen saved run never modifies the edited recipe."""
    from app.services.merge_recipes import MergeExecutionError
    from safetensors import SafetensorError

    info = {"choices": [], "saved": [], "layers": []}
    try:
        if recipe.merge_type != "checkpoint":
            return {**info, "reason": "mode"}
        a = _source(recipe, "A")
        source = {"role": "A", "algorithm": "sha256", "file_size": a.stat().st_size,
                  "value": hashes.strong_hash(a)}
        matches = [run for run in runs if _matched(run, source)]
        def option(r):
            return {"id": r.id, "name": Path(r.output_path).name, "date": r.created_at}
        info["choices"] = [option(r) for r in matches]
        if not matches:
            return {**info, "reason": "noHistory"}
        prior = next((r for r in matches if not previous_id or r.id == previous_id), None)
        if not prior:
            return {**info, "reason": "stale"}
        info["previous_id"] = prior.id
        info["previous_name"] = prior.normalized_recipe.get("name", "")
        results = [r for r in runs if r.status == "completed" and r.output_path and
                   any(f.get("role") == "A" and f.get("value") == source["value"] for f in r.source_fingerprints)]
        info["saved"] = [option(r) for r in results]
        saved = next((r for r in results if r.id == saved_id), None)
        if saved_id and not saved:
            return {**info, "reason": "stale"}
        if saved:
            recipe = MergeRecipe.model_validate(saved.normalized_recipe)
        previous = MergeRecipe.model_validate(prior.normalized_recipe)
        if previous.block_schema != recipe.block_schema:
            return {**info, "reason": "schema"}
        info["coefficients"] = [[r.alpha, r.beta] for r in (previous, recipe)]
        if any(r.normalized_calc_mode() not in {"tensor", "tensor2"} for r in (recipe, previous)):
            return {**info, "reason": "mode"}
        if not saved and recipe.dice_seed is None and (recipe.dice_mode or any(
            isinstance(rule[-1], str) for rule in _parse_elemental_rules(
                recipe.elemental_rules, BLOCK_SCHEMAS[recipe.block_schema],
            )
        )):
            return {**info, "reason": "random"}
        first = _saved_plan(prior, hashes)
        if first is None:
            return {**info, "reason": "inputs"}
        second = _saved_plan(saved, hashes) if saved else plan_for_checkpoint(
            expand_dice_recipe(recipe), a, _source(recipe, "B"),
        )
        changes = compare_plans(first, second, prior.output_content_hash, source)
        if changes is None:
            return {**info, "reason": "inputs"}
        info["layers"] = _layers(first, second, changes, recipe.block_schema)
        if saved:
            output = Path(saved.output_path)
            if (not _matched(saved, {"role": "A", "algorithm": "sha256", "file_size": output.stat().st_size,
                                     "value": hashes.strong_hash(output)})):
                return {**info, "layers": [], "reason": "stale"}
            measured = _measure(a, output, recipe.block_schema)
            for row in info["layers"]:
                row.update(measured[row["block"]])
        return info
    except (OSError, ValueError, KeyError, OverflowError, MergeExecutionError, SafetensorError):
        return {**info, "layers": [], "reason": "inputs"}
