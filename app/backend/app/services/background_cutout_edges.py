import numpy as np
from scipy import ndimage as nd


def nearest(mask, y, x):
    iy, ix = nd.distance_transform_edt(~mask, return_distances=False, return_indices=True)
    yy, xx = iy[y, x], ix[y, x]
    return yy, xx, np.hypot(yy - y, xx - x)


def correct_edges(rgb, matte, *, line, color):
    """Return adjusted alpha and straight RGB. Cross both outputs independently."""
    raw = rgb.astype(np.float32) / 255
    a = matte.astype(np.float32) / 255
    stable_bg = nd.maximum_filter(matte, size=5) <= 6
    opaque = matte >= 244
    adjusted, decontaminated = matte.copy(), rgb.copy()
    if not stable_bg.any() or not opaque.any():
        return adjusted, decontaminated
    # Restrict the search to the original silhouette boundary, including slender near-zero strands.
    band = (nd.maximum_filter(matte, size=33) >= 128) & (nd.minimum_filter(matte, size=33) <= 128)
    y, x = np.nonzero(band & (matte < 255))
    if not len(y):
        return adjusted, decontaminated
    by, bx, bd = nearest(stable_bg, y, x)
    # Median suppresses an isolated hair erroneously labelled background.
    bg = np.stack([nd.median_filter(raw[:, :, c], size=5)[by, bx] for c in range(3)], axis=1)
    src, prior = raw[y, x], a[y, x]
    bg_conf = np.clip((22 - bd) / 8, 0, 1)
    luminance = raw @ np.array([.2126, .7152, .0722], dtype=np.float32)
    if line:
        corroborated = np.zeros(len(y), bool)
        # Require independent support: a low-alpha patch whose RGB is locally
        # uniform. The nearest stringent alpha seed can itself be a missed hair.
        uniform = nd.maximum_filter(matte, size=3) < 32
        for c in range(3):
            ch = rgb[:, :, c]
            uniform &= (nd.maximum_filter(ch, 3) - nd.minimum_filter(ch, 3)) <= 8
        if uniform.any():
            uy, ux, ud = nearest(uniform, y, x)
            witness = raw[uy, ux]
            corroborated = (ud <= 40) & (np.max(np.abs(witness - src), axis=1) <= 6/255)
        # Seek a nearby foreground colour on the same colour line as the sample.
        # Compare both opaque material and darker ink; geometry is not grown indiscriminately.
        best = np.full(len(y), np.inf)
        inferred = prior.copy()
        for seeds in (opaque, (matte >= 152) & (luminance < .44), (matte >= 152) & (luminance < .24)):
            if not seeds.any():
                continue
            fy, fx, fd = nearest(seeds, y, x)
            direction = raw[fy, fx] - bg
            separation = np.sum(direction**2, axis=1)
            fraction = np.clip(np.sum((src - bg) * direction, axis=1) / np.maximum(separation, 1e-6), 0, 1)
            residual = np.sqrt(np.mean((src - (bg + fraction[:, None] * direction))**2, axis=1))
            score = residual + .004 * np.minimum(fd, 30) / 10 + .012 * np.abs(prior - fraction)
            use = (score < best) & (fd <= 22) & (separation >= .05**2 * 3)
            # A low-contrast/poorly explained background is not a reason to fill a gap.
            trust = bg_conf * np.clip(1 - residual / .14, 0, 1) * np.clip((22 - fd) / 6, 0, 1)
            inferred[use] = (prior + (fraction - prior) * trust)[use]
            best[use] = score[use]
        proposed = a.copy()
        proposed[y, x] = inferred
        attached = nd.binary_propagation(a >= .5, structure=np.ones((3, 3), bool),
                                         mask=(proposed >= .13) | (a >= .5))
        inferred = np.where((inferred <= prior) | attached[y, x], inferred, prior)
        inferred = np.where(corroborated & (prior < 32/255), np.minimum(prior, inferred), inferred)
        adjusted[y, x] = np.rint(np.clip(inferred, 0, 1) * 255).astype(np.uint8)

    if not color:
        return adjusted, decontaminated

    # Regularized inversion of C = a*F+(1-a)*B using ONLY baseline alpha.
    # Keeping both branches' inputs fixed makes a colour-only change testable byte for byte.
    gain = prior * (1 - prior) / (prior**2 + .18**2)
    shift = np.clip((src - bg) * gain[:, None], -.30, .30)
    # Do not subtract past a plausible local foreground colour. No access
    # to the reference artwork, target background or refined alpha.
    axis = src - bg
    direction = axis / np.maximum(np.linalg.norm(axis, axis=1, keepdims=True), 1e-6)
    best = np.full(len(y), np.inf)
    allowance = np.zeros(len(y), np.float32)
    for seeds in (opaque, opaque & (luminance < .44), opaque & (luminance < .24)):
        if not seeds.any():
            continue
        fy, fx, fd = nearest(seeds, y, x)
        delta = raw[fy, fx] - src
        travel = (delta * direction).sum(axis=1)
        off_axis = np.linalg.norm(delta - np.maximum(0, travel[:, None])*direction, axis=1)
        score = off_axis + .002*fd
        use = (score < best) & (fd <= 18)
        allowance[use] = (np.clip(1-off_axis/.12, 0, 1)*np.maximum(0, travel))[use]
        best[use] = score[use]
    shift *= np.minimum(1, allowance/np.maximum(np.linalg.norm(shift, axis=1), 1e-6))[:, None]
    corrected = src + .85 * bg_conf[:, None] * shift
    decontaminated[y, x] = np.rint(np.clip(corrected, 0, 1) * 255).astype(np.uint8)
    return adjusted, decontaminated
