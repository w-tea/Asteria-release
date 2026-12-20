"""Publish detector weights from a verified archive without installing its other contents."""
from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, BadZipFile
import shutil

from app.services.managed_artifacts import ManagedArtifactError
from app.services.model_library import MODEL_TYPE_EXTENSIONS


def install_detector_archive(archive, digest, index, service):
    if archive.parent.name != ".civitai-archives" or archive.name != digest+".zip":
        raise ManagedArtifactError("unexpected detector archive destination")
    model_root = archive.parent.parent
    dest = model_root / "adetailer" / ("civitai-"+digest)
    members = []
    try:
        service._validate_managed_write_path(archive)
        service._validate_managed_write_path(dest)
        dest.parent.mkdir(exist_ok=True)
        # Stage on the same volume outside all model scan directories. Never publish scripts or sidecars.
        with archive.open("rb") as src, TemporaryDirectory(dir=archive.parent) as work:
            if file_digest(src,"sha256").hexdigest()!=digest:
                raise ManagedArtifactError("managed artifact checksum mismatch")
            src.seek(0)
            with ZipFile(src) as z:
                entries=[(i,p) for i,p in service._validated_zip_entries(z,strip_single_root=False)
                         if not i.is_dir() and Path(p[-1]).suffix.lower() in MODEL_TYPE_EXTENSIONS["detailer"]]
                if not entries:
                    raise ManagedArtifactError("no detector model in archive")
                if sum(i.file_size for i,_ in entries) > min(8*1024**3,max(64*1024**2,32*archive.stat().st_size)):
                    raise ManagedArtifactError("detector archive expanded size exceeds budget")
                stage=Path(work)/"weights"; stage.mkdir()
                for info,parts in entries:
                    target=stage.joinpath(*parts)
                    target.parent.mkdir(parents=True,exist_ok=True)
                    with z.open(info) as s,target.open("xb") as f:
                        shutil.copyfileobj(s,f,length=1024*1024)
                    with target.open("rb") as f:
                        members.append((file_digest(f,"sha256").hexdigest(),info.file_size,parts))
                service._validate_managed_write_path(dest)
                if not dest.exists():
                    stage.rename(dest)
                else:
                    # A retry after interruption is harmless; existing user files are never overwritten.
                    for sha,size,parts in members:
                        existing=dest.joinpath(*parts)
                        service._validate_managed_write_path(existing)
                        if existing.stat().st_size!=size or index.strong_hash(existing)!=sha:
                            raise ManagedArtifactError("existing detector differs from the archive")
        index.record_members(digest,[(h,n) for h,n,_ in members])
    except (BadZipFile,OSError,RuntimeError) as exc:
        raise ManagedArtifactError("could not install detector archive") from exc
