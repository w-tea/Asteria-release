"""Portable curve data; a sample always carries the values, never a preset reference."""
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Fraction = Annotated[float, Field(ge=0, le=1, strict=True)]


class PresetCurve(BaseModel):
    model_config = ConfigDict(extra="forbid")
    version: Literal[1] = 1
    shape: Literal["fixed", "linear", "ease_in", "ease_out", "smooth", "step"] = "smooth"
    a: Fraction = 0.
    b: Fraction = 1.
    start: Fraction = .30
    end: Fraction = .85

    @model_validator(mode="after")
    def interval(self):
        if self.start > self.end:
            raise ValueError("Hybrid curve start must not exceed end")
        return self


class CustomCurve(BaseModel):
    model_config = ConfigDict(extra="forbid")
    version: Literal[1] = 1
    shape: Literal["polyline", "pchip"]
    points: list[tuple[Fraction, Fraction]] = Field(min_length=2)

    @model_validator(mode="after")
    def positions(self):
        xs = [point[0] for point in self.points]
        if xs[0] != 0 or xs[-1] != 1 or any(x >= y for x, y in zip(xs, xs[1:])):
            raise ValueError("Hybrid curve progress must increase from 0 to 1")
        return self


HybridCurve = Annotated[PresetCurve | CustomCurve, Field(discriminator="shape")]


class HybridSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    version: Literal["0.1.0.dev2"] = "0.1.0.dev2"
    first_sampler: Literal["euler", "dpmpp_2m"] = "euler"
    curve: HybridCurve = Field(default_factory=PresetCurve)
