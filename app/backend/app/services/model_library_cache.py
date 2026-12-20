from __future__ import annotations

import os
import threading
from _thread import LockType
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from pathlib import Path

from app.core.config import AppConfig
from app.services.external_model_libraries import (
    ExternalModelLibraryError,
    ExternalModelLibraryRepository,
    ExternalModelLibraryService,
)
from app.services.model_library import ModelLibrary, ModelLibraryScanner
from app.services.model_library import ModelLibraryItem
from app.services.model_fingerprints import ModelFingerprintService
from app.services.civitai_supplements import apply_supplements


@dataclass
class _CatalogEntry:
    library: ModelLibrary | None = None
    started: int = 0
    published: int = 0
    first_load: LockType = field(default_factory=threading.Lock)


_cache_lock = threading.Lock()
_libraries: dict[tuple[str, str, str], _CatalogEntry] = {}


def _cache_key(model_root: Path, config: AppConfig) -> tuple[str, str, str]:
    return (
        os.path.normcase(os.path.abspath(str(model_root))),
        os.path.normcase(os.path.abspath(str(config.data_dir))),
        os.path.normcase(os.path.abspath(str(config.comfy_dir))),
    )


def get_model_library(
    model_root: Path,
    *,
    config: AppConfig | None = None,
) -> ModelLibrary:
    return _load_catalog(model_root, config or AppConfig(), refresh=False)


def refresh_model_library(
    model_root: Path,
    *,
    config: AppConfig | None = None,
) -> ModelLibrary:
    return _load_catalog(model_root, config or AppConfig(), refresh=True)


def _load_catalog(model_root: Path, config: AppConfig, *, refresh: bool) -> ModelLibrary:
    key = _cache_key(model_root, config)
    while True:
        with _cache_lock:
            entry = _libraries.get(key)
            if entry is None:
                entry = _libraries[key] = _CatalogEntry()
            if not refresh and entry.library is not None:
                return entry.library
        # Coalesce cold reads for this key only. A requested refresh can overtake them.
        with nullcontext() if refresh else entry.first_load:
            with _cache_lock:
                if _libraries.get(key) is not entry:
                    continue
                if not refresh and entry.library is not None:
                    return entry.library
                entry.started += 1
                ticket = entry.started
            library = _scan_model_libraries(model_root, config=config)
            with _cache_lock:
                if _libraries.get(key) is entry:
                    if ticket < entry.published and entry.library is not None:
                        return entry.library
                    entry.library, entry.published = library, ticket
                    return library
        # Invalidation detached this entire entry while scanning. Read the new
        # view once available instead of returning or republishing the old one.
        refresh = False


def clear_model_library_cache() -> None:
    with _cache_lock:
        _libraries.clear()


def _scan_model_libraries(
    model_root: Path,
    *,
    config: AppConfig,
) -> ModelLibrary:
    local = ModelLibraryScanner(model_root).scan()
    # Impact's detector list also includes the configured engine's own model root.
    # Keep those identities out of the application selection list, which already
    # uses the engine's discovered detector names.
    managed = ModelLibraryScanner(config.comfy_dir / 'models').scan(model_types=('detailer',))
    aliases = [*local.aliases, *(
        replace(item, source='runtime', root_id='asteria-runtime')
        for item in [*managed.items, *managed.aliases]
    )]
    fingerprints = ModelFingerprintService(config.data_dir / "config" / "model-fingerprints.json")
    local_items: list[ModelLibraryItem] = []
    for item in local.items:
        relative_path = item.relative_path.as_posix()
        try:
            fingerprint = fingerprints.fast_fingerprint(
                item.path,
                root_id="asteria-local",
                model_type=item.type,
                relative_path=relative_path,
            )
        except OSError:
            local_items.append(item)
            continue
        local_items.append(
            replace(
                item,
                root_id="asteria-local",
                stable_model_id=ModelFingerprintService.stable_model_id(
                    root_id="asteria-local",
                    model_type=item.type,
                    relative_path=relative_path,
                ),
                fingerprint_algorithm=fingerprint.algorithm,
                fingerprint_version=fingerprint.version,
                fingerprint_value=fingerprint.value,
            )
        )
    service = ExternalModelLibraryService(
        ExternalModelLibraryRepository(config.data_dir / "config" / "external-model-libraries.json"),
        protected_roots=(config.root_dir, config.data_dir),
    )
    try:
        external = service.scan()
    except ExternalModelLibraryError:
        return ModelLibrary(items=apply_supplements(config.data_dir, local_items), link_health=local.link_health, aliases=aliases)
    external_items = [
        ModelLibraryItem(
            type=item.model_type,
            name=Path(item.logical_name).name,
            path=item.execution_path,
            relative_path=Path("external") / item.root_id / item.model_type / Path(item.normalized_relative_path),
            size_bytes=item.size_bytes,
            metadata={
                "external_root_id": item.root_id,
                "external_relative_path": item.normalized_relative_path,
            },
            source="external",
            root_id=item.root_id,
            stable_model_id=item.stable_model_id,
            fingerprint_algorithm=item.fingerprint_algorithm,
            fingerprint_version=item.fingerprint_version,
            fingerprint_value=item.fingerprint_value,
        )
        for item in external.items
    ]
    items = [*local_items, *external_items]
    items.sort(key=lambda item: (item.type, item.name.casefold(), str(item.relative_path).casefold()))
    return ModelLibrary(items=apply_supplements(config.data_dir, items), link_health=local.link_health, aliases=aliases)
