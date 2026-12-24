from pathlib import Path
from typing import Literal
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_version: str = "1.0.0"
    smartscan_api_key: str = ""
    cors_origins: str = "http://localhost:3000,http://localhost:5173"
    max_upload_mb: int = 100
    storage_dir: Path = Path("./storage")
    recon_engine: Literal["relief_preview", "command"] = "relief_preview"
    recon_command_template: str = ""
    gpu_name_override: str = ""

    @property
    def cors_origin_list(self) -> list[str]:
        origins = [o.strip() for o in self.cors_origins.split(",") if o.strip()]
        return origins or ["*"]

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024


settings = Settings()
settings.storage_dir.mkdir(parents=True, exist_ok=True)