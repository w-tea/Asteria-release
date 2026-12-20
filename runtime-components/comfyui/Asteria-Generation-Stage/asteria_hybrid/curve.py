"""Portable normalized curves. Evaluation depends on update index, not time or sigma."""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass, field
from math import isfinite
from typing import ClassVar


def _unit(name, value):
    if type(value) not in (float, int) or not 0 <= value <= 1:
        raise ValueError(f"{name} must be a number in [0, 1]")
    return float(value)


def _edge(h, k, slope, neighbor):
    # Limit the one-sided derivative to preserve the direction of this interval.
    estimate = slope + h / (h + k) * (slope - neighbor)
    if slope * estimate <= 0:
        return 0.
    return 3 * slope if abs(estimate) > 3 * abs(slope) else estimate


def _tangents(xs, ys):
    widths = [b - a for a, b in zip(xs, xs[1:])]
    slopes = [(b - a) / dx for a, b, dx in zip(ys, ys[1:], widths)]
    if not all(map(isfinite, slopes)):
        raise ValueError("control points too close for cubic interpolation")
    if len(slopes) == 1:
        return (slopes[0], slopes[0])
    result = [_edge(widths[0], widths[1], slopes[0], slopes[1])]
    for i in range(1, len(slopes)):
        left, right = slopes[i - 1], slopes[i]
        if left * right <= 0:
            result.append(0.)
        else:
            share = (widths[i - 1] + 2 * widths[i]) / (3 * (widths[i - 1] + widths[i]))
            result.append(1 / (share / left + (1 - share) / right))
    result.append(_edge(widths[-1], widths[-2], slopes[-1], slopes[-2]))
    return tuple(result)


@dataclass(frozen=True)
class Curve:
    shape: str
    a: float = 0.
    b: float = 1.
    start: float = 0.
    end: float = 1.
    points: tuple[tuple[float, float], ...] = ()
    _xs: tuple[float, ...] = field(default=(), init=False, repr=False)
    _slopes: tuple[float, ...] = field(default=(), init=False, repr=False)

    VERSION: ClassVar[int] = 1
    CUSTOM: ClassVar = ("polyline", "pchip")
    PRESETS: ClassVar = ("fixed", "linear", "ease_in", "ease_out", "smooth", "step")

    def __post_init__(self):
        if self.shape in self.PRESETS:
            if self.points != ():
                raise ValueError("preset curves cannot also specify points")
            for key in ("a", "b", "start", "end"):
                _unit(key, getattr(self, key))
            if self.start > self.end:
                raise ValueError("start must not exceed end")
            return
        if self.shape not in self.CUSTOM:
            raise ValueError(f"unknown curve: {self.shape!r}")
        if (self.a, self.b, self.start, self.end) != (0, 1, 0, 1):
            raise ValueError("custom points define both the interval and the weights")
        if not isinstance(self.points, (list, tuple)) or len(self.points) < 2:
            raise ValueError("expected at least two control points")
        points = []
        for i, point in enumerate(self.points):
            if not isinstance(point, (list, tuple)) or len(point) != 2:
                raise ValueError(f"expected a progress/weight pair at point {i}")
            x, y = (_unit(f"point {i}", value) for value in point)
            if points and x <= points[-1][0]:
                raise ValueError(f"progress must increase at point {i}")
            points.append((x, y))
        if points[0][0] != 0 or points[-1][0] != 1:
            raise ValueError("control points must span [0, 1]")
        xs, ys = zip(*points)
        object.__setattr__(self, "points", tuple(points))
        object.__setattr__(self, "_xs", xs)
        if self.shape == "pchip":
            object.__setattr__(self, "_slopes", _tangents(xs, ys))

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict) or type(data.get("version")) is not int or data["version"] != cls.VERSION:
            raise ValueError("unsupported curve version")
        keys = ("points",) if data.get("shape") in cls.CUSTOM else ("a", "b", "start", "end")
        if data.keys() != {"version", "shape", *keys}:
            raise ValueError(f"expected version, shape and {', '.join(keys)}")
        return cls(data["shape"], **{key: data[key] for key in keys})

    def to_dict(self):
        data = {"version": self.VERSION, "shape": self.shape}
        if self.points:
            return dict(data, points=[list(p) for p in self.points])
        return dict(data, a=self.a, b=self.b, start=self.start, end=self.end)

    def at(self, progress):
        t = _unit("progress", progress)
        if self.points:
            i = bisect_right(self._xs, t) - 1
            x, y = self.points[i]
            if t == x:
                return y
            right, z = self.points[i + 1]
            width = right - x
            u = (t - x) / width
            if not self._slopes:
                return y + (z - y) * u
            tangent = (1 - u) * self._slopes[i] - u * self._slopes[i + 1]
            value = y + (z - y) * u * u * (3 - 2 * u) + width * u * (1 - u) * tangent
            return min(max(y, z), max(min(y, z), value))
        if self.shape == "fixed" or t < self.start:
            return self.a
        if self.shape == "step" or t >= self.end:
            return self.b
        u = (t - self.start) / (self.end - self.start)
        if self.shape == "ease_in":
            u *= u
        elif self.shape == "ease_out":
            u *= 2 - u
        elif self.shape == "smooth":
            u = u * u * (3 - 2 * u)
        return self.a + (self.b - self.a) * u

    def weights(self, count):
        if type(count) is not int or count < 1:
            raise ValueError("expected a positive number of intervals")
        return tuple(self.at(i / max(count - 1, 1)) for i in range(count))
