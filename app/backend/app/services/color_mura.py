"""Edge-aware chroma smoothing shared by generation finishing and Image Edit."""
from math import cos, exp, pi, sin
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4

import numpy as np
from PIL import Image, ImageOps, PngImagePlugin

from app.services.enhancement_stages import stage_receipt


AMOUNTS = {"weak": .35, "medium": .55, "strong": 1.}


def _neighbours():
    offsets = {(0, 0): 1.}
    for ring, (radius, count) in enumerate(((1, 8), (4, 12), (9, 16), (16, 20), (24, 28), (32, 36))):
        for index in range(count):
            angle = (index + .5 * (ring % 2)) * (2 * pi / count)
            offsets[round(radius * sin(angle)), round(radius * cos(angle))] = exp(-radius**2 / (2 * 21**2))
    return offsets


def correct(image: Image.Image, strength: str, mask: Image.Image | None = None) -> Image.Image:
    """Filter chroma, not luminance; alpha and the painted mask gate neighbour samples."""
    if mask is not None and mask.size != image.size:
        raise ValueError("color_mura_mask_size_mismatch")
    rgba = np.array(image.convert("RGBA"))
    amount = AMOUNTS[strength]
    r, g, b = np.moveaxis(rgba[:, :, :3].astype(np.float32), 2, 0)
    y = .299*r + .587*g + .114*b
    cb, cr = (b-y)/1.772, (r-y)/1.402
    selection = np.ones_like(y) if mask is None else np.asarray(mask.convert("L"), dtype=np.float32)/255
    coverage = selection * (rgba[:, :, 3].astype(np.float32)/255)
    height, width = y.shape
    radius = 32
    yp, bp, rp, ap = [np.pad(v, radius, "edge") for v in (y, cb, cr, coverage)]
    offsets = _neighbours()
    for start in range(0, height, 96):
        end = min(height, start+96)
        sl = slice(start, end)
        if not coverage[sl].any():
            continue
        total = np.zeros_like(y[sl])
        sb, sr = total.copy(), total.copy()
        for (dy, dx), spatial in offsets.items():
            idx = (slice(start+radius+dy, end+radius+dy), slice(radius+dx, radius+dx+width))
            db, dr, dl = bp[idx]-cb[sl], rp[idx]-cr[sl], yp[idx]-y[sl]
            weight = spatial * ap[idx] * np.exp(-dl**2/(2*13**2) - (db**2+dr**2)/(2*10**2))
            total += weight
            sb += db * weight
            sr += dr * weight
        total = np.maximum(total, 1e-8)
        blue, red = 1.772*(sb/total), 1.402*(sr/total)
        delta = np.stack((red, -(.299*red+.114*blue)/.587, blue), axis=-1)
        delta *= (selection[sl] * (coverage[sl] > 0))[:, :, None]
        rgb = rgba[sl, :, :3]
        rgb[:] = np.clip(np.rint(rgb + amount*delta), 0, 255).astype("uint8")
    return Image.fromarray(rgba)


def finish_images(settings: dict, primary: list[dict], root: Path) -> list[dict]:
    """Only replace this job's primary files before encoding/publication, never input assets."""
    if not settings.get("color_mura_enabled"):
        return []
    if not primary:
        raise ValueError("color_mura_primary_output_missing")
    stages = []
    for index, item in enumerate(primary):
        path = Path(item["path"])
        if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
            raise ValueError("color_mura_output_outside_job")
        with Image.open(path) as source:
            fmt = source.format
            original = ImageOps.exif_transpose(source)
            fixed = correct(original, settings.get("color_mura_strength", "medium"))
            if original.mode == "RGB" or fmt == "JPEG":
                fixed = fixed.convert("RGB")
            options = {k: original.info[k] for k in ("icc_profile", "exif", "dpi") if k in original.info}
            if fmt == "PNG":
                text = PngImagePlugin.PngInfo()
                for key, value in source.text.items():
                    text.add_text(key, value)
                options["pnginfo"] = text
            if settings.get("record_enhancement_stages"):
                directory = path.parent / "_stages"
                directory.mkdir(exist_ok=True)
                before = directory / f"{uuid4().hex}_before_color_mura.png"
                original.save(before, format="PNG")
                size = max(1, int(settings.get("batch_size", 1)))
                if settings.get('hires_upscaler') == 'Topaz Photo AI':
                    size = 1
                stages.append(stage_receipt(before, "before_color_mura", seed=item.get("seed", settings.get("seed", -1)),
                    batch_index=item.get("batch_index", index//size), image_index=item.get("image_index", index%size),
                    runtime_job_id=item.get("runtime_job_id", ""), ordinal=9900))
        with NamedTemporaryFile(dir=path.parent, prefix=".color-mura-", delete=False) as tmp:
            temporary = Path(tmp.name)
        try:
            fixed.save(temporary, format=fmt, **options)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    return stages
