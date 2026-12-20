"""Run the public BEN3 alpha model without modifying the image or generation runtime."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from threading import Lock
from uuid import uuid4

import numpy as np
from PIL import Image, ImageOps, PngImagePlugin

MODEL_ID = "ben3-background-removal"
# One CPU session at a time; do not keep the model resident between editing jobs.
_inference = Lock()


def predict(image: Image.Image, model: Path) -> np.ndarray:
    import onnxruntime as ort
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])
    small = image.convert("RGB").resize((1024, 1024), Image.Resampling.LANCZOS)
    tensor = np.asarray(small, dtype=np.float32) / 255
    tensor -= np.array([.485, .456, .406], np.float32)
    tensor /= np.array([.229, .224, .225], np.float32)
    raw, = session.run(["alpha"], {"pixels": np.ascontiguousarray(tensor.transpose(2, 0, 1)[None])})
    if raw.shape != (1, 1, 1024, 1024) or not np.isfinite(raw).all():
        raise ValueError("invalid BEN3 matte")
    resized = np.asarray(Image.fromarray(raw[0, 0]).resize(image.size, Image.Resampling.BILINEAR))
    return np.rint(np.clip(resized, 0, 1) * 255).astype(np.uint8)


def compose(image, matte, *, line, color, correct=None):
    rgb = np.asarray(image.convert("RGB"))
    if line or color:
        if correct is None:
            from app.services.background_cutout_edges import correct_edges as correct
        matte, rgb = correct(rgb, matte, line=line, color=color)
    out = Image.fromarray(rgb)
    out.putalpha(Image.fromarray(np.minimum(matte, np.asarray(image.getchannel("A")))))
    return out


def png_bytes(image, provenance):
    info = PngImagePlugin.PngInfo()
    info.add_itxt("asteria_background_cutout", json.dumps(provenance, ensure_ascii=False))
    out = BytesIO()
    image.save(out, format="PNG", pnginfo=info)
    return out.getvalue()


def baseline(image, model, source_digest, model_digest, assets):
    # The editable preview variants must share ONE actual prediction. Independent
    # CPU inference runs can differ by a rounding unit at a translucent edge.
    key = sha256(f"ben3-preprocess-v1:{model_digest}:{source_digest}".encode()).hexdigest()
    path = assets / f"{key[:32]}_ben3-matte.png"
    try:
        if not path.is_symlink():
            with Image.open(path) as stored:
                if stored.mode == "L" and stored.size == image.size and stored.info.get("matte_key") == key:
                    return np.array(stored)
    except (FileNotFoundError, OSError, ValueError):
        pass
    matte = predict(image, model)
    # Reclaimable editor asset. Never replace an unexpected or user-owned file.
    assets.mkdir(parents=True, exist_ok=True)
    info = PngImagePlugin.PngInfo()
    info.add_text("matte_key", key)
    try:
        with path.open("xb") as stream:
            try:
                Image.fromarray(matte).save(stream, format="PNG", pnginfo=info)
            except OSError:
                stream.close()
                path.unlink(missing_ok=True)
                raise
    except FileExistsError:
        pass
    return matte


def prepare(source, model, *, line, color, model_digest, assets):
    with _inference:
        data = source.read_bytes()
        with Image.open(BytesIO(data)) as opened:
            image = ImageOps.exif_transpose(opened).convert("RGBA")
        source_digest = sha256(data).hexdigest()
        matte = baseline(image, model, source_digest, model_digest, assets)
        return png_bytes(compose(image, matte, line=line, color=color), {
            "source_sha256": source_digest, "model": MODEL_ID, "model_sha256": model_digest,
            "preserve_fine_edges": line, "reduce_spill": color, "width": image.width, "height": image.height,
        })


def create_png(directory: Path, suffix: str, data: bytes) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{uuid4().hex}_{suffix}.png"
    with path.open("xb") as stream:
        try:
            stream.write(data)
        except OSError:
            stream.close()
            path.unlink(missing_ok=True)
            raise
    return path
