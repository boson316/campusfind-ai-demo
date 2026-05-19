from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from config import AppSettings, validate_settings
from web import create_app


def test_web_upload_review_persists_and_serves_image(tmp_path: Path) -> None:
    db_path = tmp_path / "data" / "lost_items.sqlite3"
    storage_dir = tmp_path / "storage" / "uploads"
    app = create_app(db_path=db_path, storage_dir=storage_dir, admin_token="secret")
    client = TestClient(app)

    home = client.get("/")
    assert home.status_code == 200
    assert "智慧校園失物招領系統" in home.text
    assert home.headers["x-content-type-options"] == "nosniff"
    assert client.get("/healthz").json()["status"] == "ok"
    assert client.get("/readyz").json() == {
        "status": "ready",
        "database": True,
        "storage": True,
    }

    upload = client.post(
        "/upload",
        data={
            "location": "圖資大樓",
            "floor": "1F",
            "description": "服務台附近拾獲黑色錢包",
            "actor": "student-001",
        },
        files={"image": ("wallet.jpg", b"fake-image", "image/jpeg")},
        follow_redirects=False,
    )
    assert upload.status_code == 303
    assert db_path.is_file()
    assert len(list(storage_dir.glob("*.jpg"))) == 1

    admin_cases = client.get(
        "/api/cases",
        params={"role": "admin", "admin_token": "secret"},
    ).json()
    assert admin_cases[0]["case_id"] == "case-0001"
    assert admin_cases[0]["status"] == "待審"
    assert admin_cases[0]["label"] == "錢包"
    assert admin_cases[0]["image_path"].startswith("uploads/")

    assert client.get("/api/cases", params={"keyword": "錢包"}).json() == []

    forbidden = client.post(
        "/cases/case-0001/review",
        data={"approved": "true", "actor": "admin", "label": "錢包", "admin_token": "wrong"},
        follow_redirects=False,
    )
    assert forbidden.status_code == 403

    review = client.post(
        "/cases/case-0001/review",
        data={
            "approved": "true",
            "actor": "admin",
            "label": "錢包",
            "admin_token": "secret",
        },
        follow_redirects=False,
    )
    assert review.status_code == 303

    restarted_app = create_app(db_path=db_path, storage_dir=storage_dir, admin_token="secret")
    restarted_client = TestClient(restarted_app)

    public_cases = restarted_client.get("/api/cases", params={"keyword": "錢包"}).json()
    assert public_cases[0]["case_id"] == "case-0001"
    assert public_cases[0]["status"] == "公告中"
    image_response = restarted_client.get(f"/{public_cases[0]['image_path']}")
    assert image_response.status_code == 200
    assert image_response.content == b"fake-image"


def test_web_rejects_unsupported_image_type(tmp_path: Path) -> None:
    app = create_app(
        db_path=tmp_path / "lost_items.sqlite3",
        storage_dir=tmp_path / "uploads",
        admin_token="secret",
    )
    client = TestClient(app)

    response = client.post(
        "/upload",
        data={
            "location": "圖資大樓",
            "floor": "1F",
            "description": "不是圖片",
        },
        files={"image": ("note.txt", b"text", "text/plain")},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "只支援 JPG、PNG、WEBP 圖片"


def test_production_requires_non_default_admin_token(tmp_path: Path) -> None:
    settings = AppSettings(
        app_env="production",
        app_version="0.1.0",
        admin_token="demo-admin",
        db_path=tmp_path / "lost_items.sqlite3",
        storage_dir=tmp_path / "uploads",
        max_upload_bytes=1024,
        allowed_image_types=("image/jpeg",),
        ai_backend="stub",
        ai_model_path="yolov8n.pt",
        ai_device="cpu",
        ai_confidence_threshold=0.25,
    )

    with pytest.raises(ValueError, match="LOST_FOUND_ADMIN_TOKEN"):
        validate_settings(settings)

