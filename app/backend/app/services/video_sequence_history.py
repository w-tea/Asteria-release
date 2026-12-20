from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.schemas.generation import (
    VideoSequenceHistoryArtifact,
    VideoSequenceHistoryDetails,
    VideoSequenceHistorySegment,
)
from app.schemas.media import MediaArtifact
from app.schemas.video_sequence import VideoSequenceSegment
from app.services.media_artifacts import MediaArtifactAccessError, resolve_registered_media_artifact
from app.services.video_sequence_repository import (
    VideoSequenceNotFoundError,
    VideoSequenceRepository,
)


ASSEMBLY_HISTORY_SCHEMA = "asteria.video.sequence.assembly.history.v1"
CLIP_HISTORY_SCHEMA = "asteria.video.history.v1"
SEQUENCE_HISTORY_SCHEMA = "asteria.video.sequence.history.v1"


def is_hidden_sequence_child(item: dict[str, Any]) -> bool:
    settings = item.get("settings")
    if not isinstance(settings, dict):
        return False
    return (
        settings.get("schema_version") == CLIP_HISTORY_SCHEMA
        and isinstance(settings.get("sequence_id"), str)
        and isinstance(settings.get("segment_id"), str)
        and settings.get("library_visibility") != "standalone"
    )


@dataclass
class _HistoryIndex:
    by_id: dict[int, dict]
    clips: dict[tuple[str, str, str], list[dict]]

    @classmethod
    def build(cls, items: list[dict]) -> "_HistoryIndex":
        by_id = {item["id"]: item for item in items if type(item.get("id")) is int}
        clips = defaultdict(list)
        for child in by_id.values():
            meta = child.get("settings")
            if not isinstance(meta, dict):
                continue
            sid, segment = meta.get("sequence_id"), meta.get("segment_id")
            if not isinstance(sid, str) or not isinstance(segment, str):
                continue
            for artifact in child.get("artifacts") or ():
                if isinstance(artifact, dict) and artifact.get("kind") == "video" and isinstance(artifact.get("artifact_id"), str):
                    if artifact.get("sequence_id") not in (None, sid) or artifact.get("segment_id") not in (None, segment):
                        continue
                    clips[sid, segment, artifact["artifact_id"]].append(child)
        return cls(by_id, dict(clips))


class VideoSequenceHistoryProjector:
    def __init__(self, database_path: Path, *, accepted_roots: list[Path] | tuple[Path, ...] = (),
                 lookup_candidate: Callable[[int], dict | None] | None = None) -> None:
        self._sequences = VideoSequenceRepository(database_path)
        self._accepted_roots = tuple(accepted_roots)
        self._lookup_candidate = lookup_candidate

    def project(
        self,
        item: dict[str, Any],
        *,
        history_items: list[dict[str, Any]],
    ) -> dict[str, Any] | None:
        return self._project(item, _HistoryIndex.build(history_items))

    def _project(self, item: dict[str, Any], index: _HistoryIndex) -> dict[str, Any] | None:
        settings = item.get("settings")
        if not isinstance(settings, dict) or settings.get("schema_version") != ASSEMBLY_HISTORY_SCHEMA:
            return None
        sequence_id = settings.get("sequence_id")
        if not isinstance(sequence_id, str) or not sequence_id:
            return None
        completed = item.get("status") in {"completed", "completed_with_warnings"}
        try:
            sequence = self._sequences.get(sequence_id)
        except VideoSequenceNotFoundError:
            if not completed:
                return None
            sequence = None

        active_ids = set(sequence.active_segment_ids) if sequence else set()
        accepted_segments: list[VideoSequenceHistorySegment] = []
        historical_artifacts: list[VideoSequenceHistoryArtifact] = []
        for segment in sequence.segments if sequence else ():
            for artifact_id in segment.candidate_artifact_ids:
                generation_id = segment.candidate_generation_ids.get(artifact_id)
                if isinstance(generation_id, bool) or not isinstance(generation_id, int) or generation_id < 1:
                    continue
                is_current = (segment.segment_id in active_ids and segment.status == "accepted"
                              and artifact_id == segment.accepted_candidate_id)
                if completed and is_current:
                    continue  # The working copy is not the source of a completed movie.
                context_method = self._context_method(segment, artifact_id)
                child = index.by_id.get(generation_id)
                if child is None and self._lookup_candidate is not None:
                    # An explicitly referenced older candidate need not carry a sequence ID.
                    child = self._lookup_candidate(generation_id)
                available = self._artifact_available(child, artifact_id=artifact_id)
                common = {
                    "segment_id": segment.segment_id,
                    "ordinal": segment.ordinal,
                    "accepted_revision": (
                        segment.accepted_revision
                        if artifact_id == segment.accepted_candidate_id
                        else None
                    ),
                    "generation_id": generation_id,
                    "artifact_id": artifact_id,
                    "prompt": segment.request_snapshot.prompt,
                    "context_method": context_method,
                    "available": available,
                }
                if is_current:
                    accepted_segments.append(VideoSequenceHistorySegment.model_validate(common))
                    continue
                historical_artifacts.append(
                    VideoSequenceHistoryArtifact.model_validate(
                        {
                            **common,
                            "state": (
                                "invalidated"
                                if segment.segment_id not in active_ids
                                or segment.status == "needs_regeneration"
                                else "history"
                            ),
                        }
                    )
                )

        assembled_artifact_id = self._assembled_artifact_id(item, sequence_id)
        sidecar_artifact_ids = self._sidecar_artifact_ids(item, sequence_id)
        edit_chain = sequence.active_chain_revision if sequence else None
        chain_revision = edit_chain
        known = True
        if completed:
            recorded = self._completed_sources(settings.get("assembly_receipt"), sequence_id, index)
            known = recorded is not None
            chain_revision, accepted_segments = recorded if recorded is not None else (None, [])
            used = {clip.artifact_id for clip in accepted_segments}
            historical_artifacts = [clip for clip in historical_artifacts if clip.artifact_id not in used]
        details = VideoSequenceHistoryDetails(
            schema_version=SEQUENCE_HISTORY_SCHEMA,
            sequence_id=sequence_id,
            sequence_revision=sequence.revision if sequence else None,
            active_chain_revision=chain_revision,
            edit_chain_revision=edit_chain,
            accepted_clips_known=known,
            assembly_revision=int(settings.get("assembly_revision") or 0),
            status="completed" if completed else sequence.status,
            assembled_generation_id=int(item["id"]),
            assembled_artifact_id=assembled_artifact_id,
            sidecar_artifact_ids=sidecar_artifact_ids,
            accepted_segments=accepted_segments,
            historical_artifacts=historical_artifacts,
        )
        return details.model_dump(mode="json")

    def _completed_sources(
        self, receipt: Any, sequence_id: str, index: _HistoryIndex,
    ) -> tuple[int, list[VideoSequenceHistorySegment]] | None:
        if not isinstance(receipt, dict) or receipt.get("sequence_id") != sequence_id:
            return None
        chain = receipt.get("active_chain_revision")
        segments, revisions, sources = (receipt.get(key) for key in ("segment_ids", "accepted_revisions", "source_artifact_ids"))
        if (type(chain) is not int or chain < 1 or not isinstance(segments, list) or not segments
                or not isinstance(revisions, list) or not isinstance(sources, list)
                or not len(segments) == len(revisions) == len(sources)
                or not all(isinstance(v, str) and v for v in (*segments, *sources))
                or not all(type(v) is int and v > 0 for v in revisions)):
            return None
        contexts = receipt.get("context_receipts")
        clips = []
        for i, (segment, revision, source) in enumerate(zip(segments, revisions, sources, strict=True)):
            matches = index.clips.get((sequence_id, segment, source), [])
            child = matches[0] if len(matches) == 1 else None
            context = contexts[i] if isinstance(contexts, list) and i < len(contexts) else None
            method = context.get("method") if isinstance(context, dict) else None
            clips.append(VideoSequenceHistorySegment(
                segment_id=segment, ordinal=i, accepted_revision=revision, artifact_id=source,
                generation_id=child["id"] if child else None, prompt=str(child.get("prompt") or "") if child else "",
                context_method=method if method in ("direct_context", "reference_continuation") else None,
                available=self._artifact_available(child, artifact_id=source),
            ))
        return chain, clips

    def project_items(
        self,
        items: list[dict[str, Any]],
        *,
        history_items: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        projected: list[dict[str, Any]] = []
        index = None
        for item in items:
            details = None
            settings = item.get("settings")
            if isinstance(settings, dict) and settings.get("schema_version") == ASSEMBLY_HISTORY_SCHEMA:
                if index is None:
                    index = _HistoryIndex.build(history_items)
                details = self._project(item, index)
            projected.append({**item, "video_sequence": details})
        return projected

    @staticmethod
    def _context_method(segment: VideoSequenceSegment, artifact_id: str) -> str | None:
        receipt = segment.candidate_context_receipts.get(artifact_id)
        if not isinstance(receipt, dict) and artifact_id == segment.accepted_candidate_id:
            receipt = segment.context_receipt
        method = receipt.get("method") if isinstance(receipt, dict) else None
        return method if method in {"direct_context", "reference_continuation"} else None

    def _artifact_available(
        self,
        item: dict[str, Any] | None,
        *,
        artifact_id: str,
    ) -> bool:
        if item is None or not self._accepted_roots:
            return False
        try:
            resolve_registered_media_artifact(
                item,
                artifact_id,
                accepted_roots=list(self._accepted_roots),
                allowed_kinds={"video"},
            )
        except MediaArtifactAccessError:
            return False
        return True

    @staticmethod
    def _assembled_artifact_id(item: dict[str, Any], sequence_id: str) -> str | None:
        for raw in item.get("artifacts", []):
            try:
                artifact = MediaArtifact.model_validate(raw)
            except ValueError:
                continue
            if artifact.kind == "video" and artifact.role == "primary" and artifact.sequence_id == sequence_id:
                return artifact.artifact_id
        return None

    @staticmethod
    def _sidecar_artifact_ids(item: dict[str, Any], sequence_id: str) -> list[str]:
        result: list[str] = []
        for raw in item.get("artifacts", []):
            try:
                artifact = MediaArtifact.model_validate(raw)
            except ValueError:
                continue
            if artifact.kind == "sidecar" and artifact.role == "sidecar" and artifact.sequence_id == sequence_id:
                result.append(artifact.artifact_id)
        return result
