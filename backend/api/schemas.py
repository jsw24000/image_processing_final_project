from typing import Literal

from pydantic import BaseModel, Field


class JobAccepted(BaseModel):
    job_id: str = Field(description="Opaque job identifier; use it for status polling")
    status: Literal["queued"] = "queued"


class JobStatus(BaseModel):
    job_id: str
    status: Literal["queued", "running", "completed", "failed"]
    stage: str | None = Field(default=None, description="Actual processing stage, without estimated percentages")
    created_at: float = Field(description="Unix timestamp in seconds")
    updated_at: float
    model: str = "flashworld"
    mode: Literal["single_image", "multiview", "appearance"] = "single_image"
    source_job_id: str | None = None
    gamma: float | None = None
    assets: dict[str, str] = Field(default_factory=dict, description="Paths relative to the API origin; authentication required")
    error: dict[str, str] | None = None
    expired: bool = False
