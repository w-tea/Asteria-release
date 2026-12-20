"""Translate a Comfy sampler call into the independent Asteria Hybrid API."""
import math


def _host_weight(curve, first, levels, offset, total):
    """Use the engine's exact arithmetic only for a wholly unmixed trajectory."""
    count = len(levels) - 1
    total = count if total is None else total
    if (first not in ("euler", "dpmpp_2m") or type(offset) is not int or type(total) is not int
            or count < 1 or offset < 0 or offset + count > total
            or any(not math.isfinite(s) or not s > end >= 0 for s, end in zip(levels, levels[1:]))):
        return None  # Let the core validate and handle repeated sigmas.
    if curve.points:
        weights = {y for _, y in curve.points}
    else:
        weights = {curve.a} if curve.shape == "fixed" else {curve.a, curve.b}
    if weights not in ({0}, {1}):
        return None
    weight = weights.pop()
    return weight if first == "euler" else 1 - weight


def make_sampler(settings, *, first_sampler="euler", offset=0, total_steps=None, on_step=None,
                 scheduler=None):
    # The standalone package is needed only for a requested Hybrid trajectory.
    if __package__:
        from .asteria_hybrid import Curve, Step, sample, __version__
    else:  # Standalone adapter comparison.
        from asteria_hybrid import Curve, Step, sample, __version__
    from comfy.samplers import KSAMPLER

    curve = Curve.from_dict(settings)

    def sample_hybrid(model, x, sigmas, *, extra_args=None, callback=None, disable=False,
                      hybrid_curve, hybrid_version, first_sampler, scheduler, offset, total_steps):
        # Snapshot the schedule once, avoiding a GPU-to-CPU sync at each step.
        levels = sigmas.detach().cpu().tolist()
        options = extra_args if extra_args is not None else {}
        active = Curve.from_dict(hybrid_curve)
        trace.clear()
        weight = _host_weight(active, first_sampler, levels, offset, total_steps)
        if weight is not None:
            from comfy.samplers import sampler_object
            host = sampler_object("dpmpp_2m" if weight else "euler")

            def completed(i, state):
                end = levels[i + 1]
                reason = "terminal" if end == 0 else "initial" if i == 0 else "mixed" if weight else "euler"
                trace.append([offset + i, weight, reason])
                if on_step is not None:
                    on_step(Step(offset + i, levels[i], end, weight, reason), state)

            def observe(row):
                # The host reports pre-update x. It is the previous interval's result.
                if row["i"]:
                    completed(row["i"] - 1, row["x"])
                if callback is not None:
                    callback(row)

            result = host.sampler_function(model, x, sigmas, extra_args=options, callback=observe, disable=disable)
            completed(len(levels) - 2, result)
            return result
        batch = x.new_ones((x.shape[0],))
        index = 0

        def predict(state, sigma):
            level = sigmas[index]
            denoised = model(state, batch * level, **options)
            if callback is not None:
                callback({"i": index, "x": state, "denoised": denoised,
                          "sigma": level, "sigma_hat": level})
            return denoised

        def advance(step, state):
            nonlocal index
            trace.append([step.index, step.weight, step.reason])
            index += 1
            if on_step is not None:
                on_step(step, state)

        return sample(x, levels, predict, active,
                      first_sampler=first_sampler, offset=offset, total_steps=total_steps, on_step=advance)

    trace = []
    selected = KSAMPLER(sample_hybrid, extra_options={
        "first_sampler": first_sampler, "scheduler": scheduler,
        "hybrid_curve": curve.to_dict(), "hybrid_version": __version__,
        "offset": offset, "total_steps": total_steps,
    })
    selected.hybrid_steps = trace
    return selected


class HybridModel:
    """Use the host's noise, schedule, masks and guider but replace its integration step."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model": ("MODEL",), "plan": ("STRING",)}}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "attach"
    CATEGORY = "Asteria/internal"

    def attach(self, model, plan):
        import json
        from comfy.patcher_extension import WrappersMP
        from .asteria_hybrid import __version__

        params = json.loads(plan)
        if params.pop("version") != __version__:
            raise ValueError("Asteria Hybrid version mismatch")

        def outer(executor, noise, latent, sampler, sigmas, *args, **kwargs):
            selected = make_sampler(**params)
            return executor(noise, latent, selected, sigmas, *args, **kwargs)

        result = model.clone()
        result.add_wrapper_with_key(WrappersMP.OUTER_SAMPLE, "asteria_hybrid", outer)
        return (result,)
