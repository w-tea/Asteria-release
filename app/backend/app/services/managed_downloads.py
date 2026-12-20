from __future__ import annotations

from dataclasses import dataclass, replace
import os
from pathlib import Path
import sqlite3
from threading import Lock
import time
from typing import Any, Callable

from app.services.disk_reservation import DiskReservationError, DiskReservationService
from app.services.managed_artifacts import (
    ManagedArtifactCancelled,
    ManagedArtifactError,
    ManagedArtifactService,
    ManagedArtifactSpec,
)
from app.services.operation_executor import (
    OperationCancelled,
    OperationExecutionContext,
    OperationExecutionError,
    OperationExecutionResult,
)


DOWNLOAD_TELEMETRY_SQL = """
create table if not exists managed_download_telemetry (
    operation_id text primary key,
    bytes_downloaded integer not null,
    total_bytes integer not null,
    speed_bytes_per_second real,
    eta_seconds real,
    state text not null,
    updated_at real not null
)
"""


def managed_download_snapshot(
    spec: ManagedArtifactSpec,
    *,
    requires_runtime_stop: bool = False,
) -> dict[str, Any]:
    """Freeze a server-owned managed artifact identity for the operation queue."""
    snapshot = {
        "manifest_version": spec.manifest_version,
        "component_id": spec.component_id,
        "source_url": spec.source_url,
        "destination": str(spec.destination.absolute()),
        "expected_size": spec.expected_size,
        "checksum_sha256": spec.checksum_sha256,
        "kind": spec.kind,
        "strip_single_root": spec.strip_single_root,
        "allow_unverified": spec.allow_unverified,
        "require_https": spec.require_https,
        "max_size": spec.max_size,
    }
    if requires_runtime_stop:
        snapshot["requires_runtime_stop"] = True
    if spec.create_only:
        snapshot["create_only"] = True
    return snapshot


def validate_public_download_destination(
    destination: Path, *, allowed_roots: tuple[Path, ...], runtime_root: Path,
) -> Path:
    # Use the same lexical normalization as ManagedArtifactService before
    # testing containment. Do not resolve links here: the writer rejects
    # symlinks and reparse points on the original normalized path.
    target = Path(os.path.abspath(destination))
    if target.is_relative_to(Path(os.path.abspath(runtime_root))):
        raise OperationExecutionError("managed_download_runtime_destination_requires_setup")
    if os.name == "nt" and any(
        part != part.rstrip(" .") or ":" in part for part in target.parts[1:]
    ):
        raise OperationExecutionError("managed_download_destination_not_allowed")
    for allowed in allowed_roots:
        root = Path(os.path.abspath(allowed))
        if target != root and target.is_relative_to(root):
            return target
    raise OperationExecutionError("managed_download_destination_not_allowed")


def create_managed_download_tables(connection: sqlite3.Connection) -> None:
    connection.execute(DOWNLOAD_TELEMETRY_SQL)


@dataclass(frozen=True)
class ManagedDownloadTelemetry:
    operation_id: str
    bytes_downloaded: int
    total_bytes: int
    percent: float
    speed_bytes_per_second: float | None
    eta_seconds: float | None
    state: str


class ManagedDownloadTelemetryRepository:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        with sqlite3.connect(db_path) as connection:
            create_managed_download_tables(connection)

    def update(
        self,
        operation_id: str,
        *,
        downloaded: int,
        total: int,
        speed: float | None,
        eta: float | None,
        state: str,
    ) -> None:
        with sqlite3.connect(self.db_path) as connection:
            connection.execute(
                """
                insert into managed_download_telemetry(
                    operation_id, bytes_downloaded, total_bytes,
                    speed_bytes_per_second, eta_seconds, state, updated_at
                ) values (?, ?, ?, ?, ?, ?, ?)
                on conflict(operation_id) do update set
                    bytes_downloaded = excluded.bytes_downloaded,
                    total_bytes = excluded.total_bytes,
                    speed_bytes_per_second = excluded.speed_bytes_per_second,
                    eta_seconds = excluded.eta_seconds,
                    state = excluded.state,
                    updated_at = excluded.updated_at
                """,
                (operation_id, downloaded, total, speed, eta, state, time.time()),
            )

    def get(self, operation_id: str) -> ManagedDownloadTelemetry | None:
        with sqlite3.connect(self.db_path) as connection:
            row = connection.execute(
                "select * from managed_download_telemetry where operation_id = ?",
                (operation_id,),
            ).fetchone()
        if row is None:
            return None
        downloaded, total = int(row[1]), int(row[2])
        return ManagedDownloadTelemetry(
            operation_id=operation_id,
            bytes_downloaded=downloaded,
            total_bytes=total,
            percent=downloaded / total * 100 if total else 0,
            speed_bytes_per_second=float(row[3]) if row[3] is not None else None,
            eta_seconds=float(row[4]) if row[4] is not None else None,
            state=str(row[5]),
        )


_discard_lock = Lock()
_discard_requests: set[str] = set()


def request_partial_discard(operation_id: str) -> None:
    with _discard_lock:
        _discard_requests.add(operation_id)


def consume_partial_discard(operation_id: str) -> bool:
    with _discard_lock:
        existed = operation_id in _discard_requests
        _discard_requests.discard(operation_id)
        return existed


def partial_discard_requested(operation_id: str) -> bool:
    with _discard_lock:
        return operation_id in _discard_requests


class ManagedDownloadOperationExecutor:
    version = "managed-download-v1.2"

    def __init__(
        self,
        *,
        temp_root: Path,
        db_path: Path,
        disk_reservations: DiskReservationService | None = None,
        service_factory: Callable[..., ManagedArtifactService] = ManagedArtifactService,
        runtime_stopper: Callable[[], object] | None = None,
        public_destination_check: Callable[[Path], Path] | None = None,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self.temp_root = temp_root
        self.telemetry = ManagedDownloadTelemetryRepository(db_path)
        self.disk_reservations = disk_reservations or DiskReservationService()
        self.service_factory = service_factory
        self.runtime_stopper = runtime_stopper
        self.public_destination_check = public_destination_check
        self.monotonic = monotonic

    def resource_claims(self, _snapshot: dict[str, Any]) -> tuple[str, ...]:
        return ("network_download", "disk_write_heavy")

    def execute(self, context: OperationExecutionContext) -> OperationExecutionResult:
        snapshot = context.request_snapshot
        spec = self._spec(snapshot)
        # Only server-built setup snapshots have this key. The public request
        # schema forbids it, and retry takes its snapshot from the repository.
        # Recheck pre-update public jobs as well as newly queued ones.
        if self.public_destination_check is not None and "allow_unverified" not in snapshot:
            spec = replace(spec, destination=self.public_destination_check(spec.destination))
        requires_runtime_stop = snapshot.get("requires_runtime_stop") is True
        if requires_runtime_stop and self.runtime_stopper is None:
            raise OperationExecutionError(
                "managed_download_runtime_stop_unavailable",
                retryable=True,
            )
        started = self.monotonic()
        last_time = started
        last_bytes = 0

        def progress(_component_id: str, downloaded: int, total: int) -> None:
            nonlocal last_time, last_bytes
            context.raise_if_cancelled()
            now = self.monotonic()
            elapsed = now - last_time
            speed = (downloaded - last_bytes) / elapsed if elapsed > 0 else None
            eta = (total - downloaded) / speed if speed and speed > 0 else None
            self.telemetry.update(
                context.operation.operation_id,
                downloaded=downloaded,
                total=total,
                speed=speed,
                eta=eta,
                state="running",
            )
            context.report_progress(downloaded, total, "bytes", phase="downloading")
            last_time, last_bytes = now, downloaded

        options = {}
        stage_root = self.temp_root
        if snapshot.get("civitai") is True:
            from app.services.civitai_download import open_model_file
            options["opener"] = open_model_file
            stage_root = spec.destination.parent / ".asteria-downloads"
        elif snapshot.get("huggingface") is True:
            from app.services.huggingface_catalog import open_model_file
            options["opener"] = open_model_file
            stage_root = spec.destination.parent / ".asteria-downloads"
        service = self.service_factory(
            stage_root,
            **options,
            progress_callback=progress,
            cancel_requested=lambda: context.cancel_requested,
            before_publish=self.runtime_stopper if requires_runtime_stop else None,
        )
        partial_ref = (f"download-partial:{spec.component_id}",)
        bounded_size = spec.expected_size or spec.size_limit
        try:
            with self.disk_reservations.reserve(
                spec.destination.parent,
                bounded_size,
                owner_id=context.operation.operation_id,
            ):
                result = service.acquire(spec)
                if snapshot.get("civitai") is True and snapshot.get("civitai_detector_archive") is True:
                    from app.core.config import AppConfig
                    from app.services.civitai_index import index_for
                    from app.services.civitai_detector_archive import install_detector_archive
                    install_detector_archive(spec.destination,spec.checksum_sha256,index_for(AppConfig()),service)
            if snapshot.get("civitai") is True or snapshot.get("huggingface") is True:
                from app.services.model_library_cache import clear_model_library_cache
                clear_model_library_cache()
            completed_size = result.downloaded_bytes or spec.expected_size or bounded_size
            self.telemetry.update(
                context.operation.operation_id,
                downloaded=completed_size,
                total=completed_size,
                speed=None,
                eta=0,
                state="completed",
            )
            return OperationExecutionResult(
                artifact_refs=(f"managed-component:{spec.component_id}",),
            )
        except (ManagedArtifactCancelled, OperationCancelled) as exc:
            discard = partial_discard_requested(context.operation.operation_id)
            if discard:
                service.discard_partial(spec)
            has_partial = service.has_valid_partial(spec)
            self.telemetry.update(
                context.operation.operation_id,
                downloaded=self._partial_size(service, spec),
                total=bounded_size,
                speed=None,
                eta=None,
                state="cancelled",
            )
            consume_partial_discard(context.operation.operation_id)
            raise OperationCancelled(
                artifact_refs=partial_ref if has_partial else (),
            ) from exc
        except DiskReservationError as exc:
            self.telemetry.update(
                context.operation.operation_id,
                downloaded=0,
                total=bounded_size,
                speed=None,
                eta=None,
                state="failed",
            )
            raise OperationExecutionError("disk_space_insufficient", retryable=True) from exc
        except ManagedArtifactError as exc:
            has_partial = service.has_valid_partial(spec)
            self.telemetry.update(
                context.operation.operation_id,
                downloaded=self._partial_size(service, spec),
                total=bounded_size,
                speed=None,
                eta=None,
                state="failed",
            )
            code = self._error_code(exc, civitai=snapshot.get("civitai") is True)
            raise OperationExecutionError(
                code,
                retryable=True,
                artifact_refs=partial_ref if has_partial else (),
            ) from exc

    @staticmethod
    def _spec(snapshot: dict[str, Any]) -> ManagedArtifactSpec:
        return ManagedArtifactSpec(
            manifest_version=int(snapshot["manifest_version"]),
            component_id=str(snapshot["component_id"]),
            source_url=str(snapshot["source_url"]),
            destination=Path(str(snapshot["destination"])),
            expected_size=(
                int(snapshot["expected_size"])
                if snapshot.get("expected_size") is not None
                else None
            ),
            checksum_sha256=(
                str(snapshot["checksum_sha256"])
                if snapshot.get("checksum_sha256") is not None
                else None
            ),
            kind=str(snapshot["kind"]),
            create_only=snapshot.get("create_only") is True,
            strip_single_root=bool(snapshot.get("strip_single_root", False)),
            allow_unverified=bool(snapshot.get("allow_unverified", False)),
            require_https=bool(snapshot.get("require_https", False)),
            max_size=(
                int(snapshot["max_size"])
                if snapshot.get("max_size") is not None
                else None
            ),
        )

    @staticmethod
    def _partial_size(service: ManagedArtifactService, spec: ManagedArtifactSpec) -> int:
        try:
            return service.part_path_for(spec).stat().st_size
        except OSError:
            return 0

    @staticmethod
    def _error_code(error: ManagedArtifactError, *, civitai: bool = False) -> str:
        message = str(error)
        if "destination already exists" in message:
            return "model_destination_exists"
        if "HTTP Error 401" in message or "HTTP Error 403" in message:
            if civitai:
                from app.services.civitai_download import download_denial_code
                return download_denial_code()
            return "model_download_access_denied"
        if "checksum" in message:
            return "managed_download_checksum_mismatch"
        if "size" in message:
            return "managed_download_size_mismatch"
        if "interrupted" in message:
            return "managed_download_interrupted"
        return "managed_download_failed"
