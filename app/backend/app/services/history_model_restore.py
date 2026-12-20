"""Resolve historical selections against the model library, without changing history or defaults."""
from __future__ import annotations

from pathlib import PureWindowsPath

from app.services.generation_reproduction import generation_asset_candidates
from app.services.model_fingerprints import ModelFingerprintService
from app.services.model_library import ModelLibrary


def restore_history_models(item: dict, library: ModelLibrary, slot_types: dict[str, str],
                           hashes: ModelFingerprintService) -> dict:
    settings = item.get("settings") or {}
    snapshots = {r["slot_id"]: r for r in settings.get("model_reference_snapshots") or []
                 if isinstance(r, dict) and isinstance(r.get("slot_id"), str)}
    assets = (settings.get("generation_assets") or {})
    assets = assets.get("assets") if isinstance(assets, dict) else None
    slots, issues = {}, []
    for slot, reference in (item.get("model_slots") or {}).items():
        if not isinstance(reference, str):
            continue
        kind = slot_types.get(slot)
        saved = snapshots.get(slot, {})
        recorded = [a for a in assets or [] if isinstance(a, dict) and a.get("role") == slot]
        if kind and not reference:
            slots[slot] = ""
            continue
        path, reason = _resolve(reference, kind, saved, recorded, library, hashes)
        if path is not None:
            slots[slot] = path
        else:
            issues.append({"slot": slot, "reference": reference, "reason": reason})
    return {"slots": slots, "issues": issues}


def _resolve(reference, kind, saved, recorded, library, hashes):
    if not kind:
        return None, "unverified"
    key = saved.get("stable_model_id")
    fingerprint_path = None
    if key:
        if saved.get("model_type") != kind:
            return None, "unverified"
        candidates = [m for m in library.by_type(kind) if m.root_id == saved.get("root_id")]
        matches = [m for m in candidates if m.stable_model_id == key]
        # A previous migration may have bound a different file. Do not let the
        # migration contradict an explicit original path.
        if PureWindowsPath(reference).is_absolute():
            old = saved.get("execution_path")
            if (old or matches) and PureWindowsPath(old or str(matches[0].path)) != PureWindowsPath(reference):
                return None, "unverified"
            # An external checkpoint may gain or lose a same-name sibling.
            # Its short catalog ID can then change owners while the original
            # file, path and recorded fingerprint remain entirely unchanged.
            recorded_name = saved.get("normalized_relative_path")
            if (old and kind == "checkpoint" and isinstance(recorded_name, str) and saved.get("root_id")
                    and saved.get("fingerprint_value")
                    and key == hashes.stable_model_id(root_id=saved["root_id"], model_type=kind,
                                                      relative_path=recorded_name)):
                exact = [m for m in candidates if m.source == "external"
                         and PureWindowsPath(str(m.path)) == PureWindowsPath(old)]
                if exact:
                    matches = exact
                    fingerprint_path = recorded_name
        if not saved.get("execution_path") and not PureWindowsPath(reference).is_absolute():
            # A post-hoc migration ID does not establish which namesake ran.
            if len(generation_asset_candidates(reference, kind, library, include_hidden_names=True)) > 1:
                return None, "ambiguous"
    else:
        matches = generation_asset_candidates(reference, kind, library, include_hidden_names=True)
    if len(matches) != 1:
        return None, "ambiguous" if matches else "notListed"
    model = matches[0]
    if any(a.get("status") == "ambiguous" for a in recorded):
        return None, "ambiguous"
    try:
        if key and saved.get("fingerprint_value"):
            actual = hashes.fast_fingerprint(model.path, root_id=model.root_id, model_type=kind,
                                             relative_path=fingerprint_path or model.metadata.get("external_relative_path") or model.relative_path.as_posix())
            if (actual.algorithm, actual.version, actual.value) != (
                saved.get("fingerprint_algorithm"), saved.get("fingerprint_version"), saved["fingerprint_value"],
            ):
                return None, "changed"
        else:
            # Do not open a path supplied by history. Only read current catalog entries.
            model.path.stat()
        # A later rescan can produce a fast ID, but cannot supersede different
        # content actually recorded during generation. Normal unchanged files
        # reuse the existing content-hash cache.
        expected = {a["sha256"] for a in recorded if a.get("status") == "recorded" and a.get("sha256")}
        if expected and (len(expected) != 1 or hashes.strong_hash(model.path) not in expected):
            return None, "changed"
    except (FileNotFoundError, NotADirectoryError):
        return None, "missing"
    except OSError:
        return None, "unverified"
    return str(model.path), None
