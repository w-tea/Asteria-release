"""Deterministic Euler / DPM++ 2M interpolation for caller-provided denoisers."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, log, log1p
from typing import Callable, Iterable, TypeVar

from .curve import Curve


T = TypeVar("T")


@dataclass(frozen=True)
class Step:
    index: int
    sigma: float
    next_sigma: float
    weight: float
    reason: str


def _log_length(high: float, low: float) -> float:
    if high <= low * 2:
        return log1p((high - low) / low)
    return log(high) - log(low)


def sample(initial: T, sigmas: Iterable[float], predict: Callable[[T, float], T], curve: Curve,
           *, first_sampler: str = "euler", on_step: Callable[[Step, T], None] | None = None,
           offset: int = 0, total_steps: int | None = None) -> T:
    """Run one trajectory; predict returns denoised data, not noise.

    A separate invocation always starts without prediction history. For a split
    schedule use offset and total_steps to keep the original curve positions.
    The optional observer receives the state after each interval, including holds.
    """
    if first_sampler not in ("euler", "dpmpp_2m"):
        raise ValueError("first_sampler must be euler or dpmpp_2m")
    levels = tuple(float(s) for s in sigmas)
    count = len(levels) - 1
    total = count if total_steps is None else total_steps
    if (type(offset) is not int or type(total) is not int or count < 1
            or offset < 0 or offset + count > total):
        raise ValueError("expected at least one interval within the full schedule")
    for i, (s, end) in enumerate(zip(levels, levels[1:])):
        if not isfinite(s) or not isfinite(end) or not s >= end >= 0:
            raise ValueError(f"interval {offset+i}: expected finite nonincreasing nonnegative sigmas, got {s} -> {end}")

    state = initial
    previous = None
    last_length = 0.
    for i, (s, end) in enumerate(zip(levels, levels[1:]), offset):
        weight = curve.at(i / max(total - 1, 1))
        if first_sampler == "dpmpp_2m":
            weight = 1 - weight
        if s == end:
            reason = "unchanged"
        else:
            denoised = predict(state, s)
            if end == 0:
                state = denoised
                reason = "terminal"
            else:
                length = _log_length(s, end)
                target = denoised
                if previous is None:
                    reason = "initial"
                elif weight == 0:
                    reason = "euler"
                else:
                    gain = .5 * weight * length / last_length
                    target = denoised + (denoised - previous) * gain
                    reason = "mixed"
                ratio = end / s
                state = state * ratio + target * (1 - ratio)
                previous, last_length = denoised, length
                del target
            del denoised
        if on_step is not None:
            on_step(Step(i, s, end, weight, reason), state)
    return state
