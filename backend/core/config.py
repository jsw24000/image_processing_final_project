from pathlib import Path

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="FLASHWORLD_", env_file=".env", extra="ignore")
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

    @field_validator("data_root", "source")
    @classmethod
    def absolute_path(cls, value: Path) -> Path:
        return value.expanduser().resolve()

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
