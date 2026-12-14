"""Request and response models for the API."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, field_validator


class Sample(BaseModel):
    """One depth sample. Only DEPTH_MD and GR are required; send whatever other curves exist."""

    model_config = ConfigDict(extra="ignore")

    DEPTH_MD: float = Field(..., description="Measured depth in metres")
    GR: float = Field(..., description="Gamma ray, API units")
    RHOB: float | None = Field(None, description="Bulk density, g/cc")
    NPHI: float | None = Field(None, description="Neutron porosity, fraction")
    DTC: float | None = Field(None, description="Compressional slowness, us/ft")
    RDEP: float | None = Field(None, description="Deep resistivity, ohm.m")
    RMED: float | None = None
    RSHA: float | None = None
    PEF: float | None = None
    CALI: float | None = None
    BS: float | None = None
    SP: float | None = None
    DRHO: float | None = None
    X_LOC: float | None = None
    Y_LOC: float | None = None
    Z_LOC: float | None = None
    GROUP: str | None = Field(None, description="Lithostratigraphic group, e.g. 'HORDALAND GP.'")
    FORMATION: str | None = None

    @field_validator("GR")
    @classmethod
    def gr_range(cls, v: float) -> float:
        if not 0 <= v <= 1000:
            raise ValueError("GR must be between 0 and 1000 API")
        return v

    @field_validator("RHOB")
    @classmethod
    def rhob_range(cls, v: float | None) -> float | None:
        if v is not None and not 1.0 <= v <= 3.5:
            raise ValueError("RHOB must be between 1.0 and 3.5 g/cc")
        return v


class WellRequest(BaseModel):
    well: str = Field("well", max_length=100)
    samples: list[Sample] = Field(..., min_length=1, max_length=200_000)
    include_probabilities: bool = False

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "well": "demo",
                "samples": [
                    {"DEPTH_MD": 1500.0, "GR": 110.2, "RHOB": 2.45, "NPHI": 0.38, "DTC": 112, "RDEP": 1.4},
                    {"DEPTH_MD": 1500.152, "GR": 42.7, "RHOB": 2.25, "NPHI": 0.20, "DTC": 88, "RDEP": 6.1},
                ],
            }
        }
    )


class DepthPrediction(BaseModel):
    DEPTH_MD: float
    lithology: str
    code: int
    confidence: float
    probabilities: dict[str, float] | None = None


class WellResponse(BaseModel):
    well: str
    n_samples: int
    model_used: str = Field(..., description="with-tops if GROUP/FORMATION were sent, otherwise logs-only")
    lithology_fractions: dict[str, float]
    predictions: list[DepthPrediction]
    curves_used: list[str]
