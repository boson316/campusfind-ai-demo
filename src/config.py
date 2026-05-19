from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ALLOWED_IMAGE_TYPES = ("image/jpeg", "image/png", "image/webp")
ALLOWED_AI_BACKENDS = ("stub", "yolov8n")


@dataclass(frozen=True)
class AppSettings:
    app_env: str
    app_version: str
    admin_token: str
    db_path: Path
    storage_dir: Path
    max_upload_bytes: int
    allowed_image_types: tuple[str, ...]
    ai_backend: str
    ai_model_path: str
    ai_device: str
    ai_confidence_threshold: float

    @property
    def is_production(self) -> bool:
        return self.app_env.lower() == "production"


def load_settings() -> AppSettings:
    app_env = os.environ.get("APP_ENV", "development")
    token = os.environ.get("LOST_FOUND_ADMIN_TOKEN", "demo-admin")
    settings = AppSettings(
        app_env=app_env,
        app_version=os.environ.get("APP_VERSION", "0.1.0"),
        admin_token=token,
        db_path=Path(os.environ.get("LOST_FOUND_DB_PATH", PROJECT_ROOT / "data" / "lost_items.sqlite3")),
        storage_dir=Path(os.environ.get("LOST_FOUND_UPLOAD_DIR", PROJECT_ROOT / "storage" / "uploads")),
        max_upload_bytes=int(os.environ.get("LOST_FOUND_MAX_UPLOAD_BYTES", str(5 * 1024 * 1024))),
        allowed_image_types=_parse_allowed_types(os.environ.get("LOST_FOUND_ALLOWED_IMAGE_TYPES")),
        ai_backend=os.environ.get("LOST_FOUND_AI_BACKEND", "stub").strip().lower(),
        ai_model_path=os.environ.get("LOST_FOUND_AI_MODEL_PATH", "yolov8n.pt"),
        ai_device=os.environ.get("LOST_FOUND_AI_DEVICE", "cpu"),
        ai_confidence_threshold=float(os.environ.get("LOST_FOUND_AI_CONFIDENCE_THRESHOLD", "0.25")),
    )
    validate_settings(settings)
    return settings


def validate_settings(settings: AppSettings) -> None:
    if settings.max_upload_bytes <= 0:
        raise ValueError("LOST_FOUND_MAX_UPLOAD_BYTES must be greater than 0")
    if not settings.allowed_image_types:
        raise ValueError("LOST_FOUND_ALLOWED_IMAGE_TYPES must not be empty")
    if settings.ai_backend not in ALLOWED_AI_BACKENDS:
        raise ValueError(f"LOST_FOUND_AI_BACKEND must be one of: {', '.join(ALLOWED_AI_BACKENDS)}")
    if not 0 <= settings.ai_confidence_threshold <= 1:
        raise ValueError("LOST_FOUND_AI_CONFIDENCE_THRESHOLD must be between 0 and 1")
    if settings.is_production and settings.admin_token == "demo-admin":
        raise ValueError("LOST_FOUND_ADMIN_TOKEN must be changed in production")


def _parse_allowed_types(raw: str | None) -> tuple[str, ...]:
    if raw is None:
        return DEFAULT_ALLOWED_IMAGE_TYPES
    values = tuple(item.strip() for item in raw.split(",") if item.strip())
    return values
