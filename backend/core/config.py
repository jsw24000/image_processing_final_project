from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="FLASHWORLD_", env_file=".env", extra="ignore",
                                      populate_by_name=True)
    data_root: Path = Path("/data/3dsm/image_processing_final_project")
    source: Path = Path(__file__).resolve().parents[2] / "third_party/FlashWorld"
    api_key: SecretStr = Field(min_length=32)
    queue_capacity: int = Field(default=3, ge=1, le=100)
    job_timeout_seconds: float = Field(default=1800, gt=0)
    max_upload_bytes: int = Field(default=10 * 1024 * 1024, ge=1024)
    max_image_pixels: int = Field(default=24_000_000, ge=1)
    min_image_side: int = Field(default=64, ge=1)
    cors_origins: list[str] = []
    min_free_bytes: int = Field(default=10 * 1024**3, ge=0)
    retention_days: int = Field(default=7, ge=1)
    max_jobs_bytes: int = Field(default=100 * 1024**3, ge=1)
    offload_t5: bool = False
    offload_vae: bool = False
    offload_transformer_during_vae: bool = False
    preview_video: bool = True
    world_generation_model: Literal["flashworld", "lyra2_dmd"] = Field(
        default="flashworld", validation_alias="WORLD_GENERATION_MODEL")
    lyra_data_root: Path | None = Field(default=None, validation_alias="LYRA2_DATA_ROOT")
    lyra_environment: Path | None = Field(default=None, validation_alias="LYRA2_ENV")
    lyra_source: Path = Field(default=Path(__file__).resolve().parents[2] / "third_party/lyra/Lyra-2",
                              validation_alias="LYRA2_SOURCE")
    lyra_frames: Literal[81, 161, 321, 481] = Field(default=161, validation_alias="LYRA2_FRAMES")
    lyra_resolution: Literal["auto", "480,704", "480,832", "512,512"] = Field(
        default="480,704", validation_alias="LYRA2_RESOLUTION")
    lyra_orbit_degrees: Literal[15, 30, 60, 90, 180] = Field(default=30, validation_alias="LYRA2_ORBIT_DEGREES")
    lyra_gs_down_ratio: Literal[2, 4] = Field(default=2, validation_alias="LYRA2_GS_DOWN_RATIO")
    lyra_da3_max_frames: Literal[32, 64, 128] = Field(default=128, validation_alias="LYRA2_DA3_MAX_FRAMES")
    lyra_default_trajectory: Literal["landscape", "orbit", "lookback"] = Field(
        default="landscape", validation_alias="LYRA2_DEFAULT_TRAJECTORY")
    lyra_multiview_max_images: int = Field(default=8, ge=2, le=16,
                                          validation_alias="LYRA2_MULTIVIEW_MAX_IMAGES")
    lyra_multiview_gs_down_ratio: Literal[2, 4] = Field(
        default=2, validation_alias="LYRA2_MULTIVIEW_GS_DOWN_RATIO")
    image_api_base_url: str = Field(default="", validation_alias="IMAGE_API_BASE_URL")
    image_api_key: SecretStr = Field(default="", validation_alias="IMAGE_API_KEY")
    image_model: str = Field(default="", validation_alias="IMAGE_MODEL")
    image_quality: Literal["low", "medium", "high", "auto"] = "medium"
    image_timeout_seconds: float = Field(default=180, gt=0, le=600)
    image_sr_enabled: bool = True
    image_sr_weights: Path | None = None

    @field_validator("data_root", "source")
    @classmethod
    def absolute_path(cls, value: Path) -> Path:
        return value.expanduser().resolve()

    @field_validator("lyra_data_root", "lyra_environment", "lyra_source", "image_sr_weights")
    @classmethod
    def optional_absolute_path(cls, value: Path | None) -> Path | None:
        return value.expanduser().resolve() if value is not None else None

    @field_validator("lyra_frames", "lyra_orbit_degrees", "lyra_gs_down_ratio", "lyra_da3_max_frames",
                     "lyra_multiview_gs_down_ratio", mode="before")
    @classmethod
    def frame_count_from_environment(cls, value):
        # Settings reads environment values as strings, including numeric Literals.
        return int(value) if isinstance(value, str) and value.isdecimal() else value

    @field_validator("api_key")
    @classmethod
    def not_placeholder(cls, value: SecretStr) -> SecretStr:
        if value.get_secret_value().startswith(("replace-with", "change-me")):
            raise ValueError("Replace the example API key before starting the service")
        return value

    @property
    def jobs_dir(self) -> Path:
        return self.data_root / "jobs"

    @property
    def database(self) -> Path:
        return self.data_root / "jobs.sqlite3"

    def prepare(self):
        for folder in (self.jobs_dir, self.data_root / "logs"):
            folder.mkdir(parents=True, exist_ok=True)
