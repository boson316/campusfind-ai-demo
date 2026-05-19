from __future__ import annotations

import html
import uuid
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

try:
    from .app import (
        CASE_STATUSES,
        LOST_ITEM_LABELS,
        LostItemCase,
        apply_ai_result,
        browse_by_label,
        change_case_status,
        create_lost_item_case,
        privacy_action_for_upload,
        review_case,
        run_ai_inference,
        search_cases,
        visible_cases,
    )
    from .config import AppSettings, load_settings
    from .repository import CaseRepository
except ImportError:  # pragma: no cover - allows `python -m pytest` with tests/conftest.py.
    from app import (
        CASE_STATUSES,
        LOST_ITEM_LABELS,
        LostItemCase,
        apply_ai_result,
        browse_by_label,
        change_case_status,
        create_lost_item_case,
        privacy_action_for_upload,
        review_case,
        run_ai_inference,
        search_cases,
        visible_cases,
    )
    from config import AppSettings, load_settings
    from repository import CaseRepository


ALLOWED_IMAGE_TYPES = {
    "image/jpeg": ".jpg",
    "image/png": ".png",
    "image/webp": ".webp",
}


def _escape(value: Any) -> str:
    return html.escape(str(value), quote=True)


def _case_to_dict(case: LostItemCase) -> dict[str, Any]:
    def convert(value: Any) -> Any:
        if is_dataclass(value):
            return {key: convert(item) for key, item in asdict(value).items()}
        if isinstance(value, tuple):
            return [convert(item) for item in value]
        return value

    return convert(case)


def _find_case(repo: CaseRepository, case_id: str) -> LostItemCase:
    case = repo.get_case(case_id)
    if case is not None:
        return case
    raise HTTPException(status_code=404, detail="case not found")


def _require_admin_token(received: str, expected: str) -> None:
    if received != expected:
        raise HTTPException(status_code=403, detail="invalid admin token")


async def _save_upload(
    file: UploadFile,
    storage_dir: Path,
    *,
    allowed_image_types: tuple[str, ...],
    max_upload_bytes: int,
) -> str:
    if not file.filename:
        raise HTTPException(status_code=400, detail="請選擇圖片")
    if file.content_type not in allowed_image_types:
        raise HTTPException(status_code=400, detail="只支援 JPG、PNG、WEBP 圖片")

    content = await file.read()
    if len(content) > max_upload_bytes:
        raise HTTPException(status_code=400, detail="圖片大小不可超過 5MB")

    storage_dir.mkdir(parents=True, exist_ok=True)
    filename = f"{uuid.uuid4().hex}{ALLOWED_IMAGE_TYPES[file.content_type]}"
    target = storage_dir / filename
    target.write_bytes(content)
    return f"uploads/{filename}"


def _case_card(case: LostItemCase, *, admin: bool) -> str:
    privacy = privacy_action_for_upload(case.image_path, case.description)
    image_src = f"/{case.image_path}" if case.image_path.startswith("uploads/") else ""
    image_preview = (
        f"<img class='preview' src='{_escape(image_src)}' alt='失物圖片預覽'>"
        if image_src
        else ""
    )
    audit_rows = "".join(
        f"<li>{_escape(record.at)} / {_escape(record.actor)} / {_escape(record.action)}"
        f"{' / ' + _escape(record.note) if record.note else ''}</li>"
        for record in case.audit_log
    )
    admin_actions = ""
    if admin:
        label_options = "".join(
            f"<option value='{_escape(label)}' {'selected' if label == case.label else ''}>"
            f"{_escape(label)}</option>"
            for label in LOST_ITEM_LABELS
        )
        status_options = "".join(
            f"<option value='{_escape(status)}' {'selected' if status == case.status else ''}>"
            f"{_escape(status)}</option>"
            for status in CASE_STATUSES
        )
        admin_actions = f"""
        <form method="post" action="/cases/{_escape(case.case_id)}/review" class="inline-form">
          <input type="hidden" name="actor" value="admin">
          <input name="admin_token" placeholder="管理 token" required>
          <select name="label">{label_options}</select>
          <button name="approved" value="true" type="submit">覆核通過公告</button>
          <button name="approved" value="false" type="submit">退回待審</button>
        </form>
        <form method="post" action="/cases/{_escape(case.case_id)}/status" class="inline-form">
          <input type="hidden" name="actor" value="admin">
          <input name="admin_token" placeholder="管理 token" required>
          <select name="status">{status_options}</select>
          <button type="submit">更新狀態</button>
        </form>
        """

    return f"""
    <article class="card">
      <div class="row">
        <strong>{_escape(case.case_id)}</strong>
        <span class="pill">{_escape(case.status)}</span>
        <span class="pill">{_escape(case.label)} / {case.confidence:.2f}</span>
      </div>
      {image_preview}
      <p>{_escape(case.description)}</p>
      <p class="muted">{_escape(case.location)} {_escape(case.floor)} · {_escape(case.image_path)}</p>
      <p class="muted">模型：{_escape(case.model_version or '尚未推論')} · 人工覆核：{_escape(case.manual_review_required)}</p>
      <p class="muted">隱私處理：{_escape(privacy['public_display'])} / {_escape(privacy['action'])}</p>
      {admin_actions}
      <details>
        <summary>稽核紀錄</summary>
        <ul>{audit_rows}</ul>
      </details>
    </article>
    """


def _render_page(
    repo: CaseRepository,
    *,
    message: str = "",
    keyword: str = "",
    label: str = "",
) -> str:
    all_cases = repo.list_cases()
    public_cases = browse_by_label(all_cases, label) if label else search_cases(all_cases, keyword)
    public_cards = "".join(_case_card(case, admin=False) for case in public_cases)
    admin_cards = "".join(_case_card(case, admin=True) for case in visible_cases(all_cases, role="admin"))
    label_options = "".join(f"<option value='{_escape(item)}'>{_escape(item)}</option>" for item in LOST_ITEM_LABELS)
    return f"""
    <!doctype html>
    <html lang="zh-Hant">
    <head>
      <meta charset="utf-8">
      <meta name="viewport" content="width=device-width, initial-scale=1">
      <title>智慧校園失物招領系統</title>
      <style>
        body {{ margin: 0; font-family: system-ui, sans-serif; background: #f6f7fb; color: #182033; }}
        header {{ padding: 28px 36px; background: #1f3a5f; color: white; }}
        main {{ max-width: 1120px; margin: 0 auto; padding: 24px; display: grid; gap: 20px; }}
        section {{ background: white; border-radius: 16px; padding: 20px; box-shadow: 0 8px 28px #1f29371a; }}
        input, textarea, select, button {{ font: inherit; padding: 10px; border-radius: 10px; border: 1px solid #cbd5e1; }}
        textarea {{ min-height: 80px; }}
        button {{ cursor: pointer; background: #2563eb; color: white; border: 0; }}
        .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; }}
        .card {{ border: 1px solid #e2e8f0; border-radius: 14px; padding: 16px; margin-top: 12px; }}
        .row {{ display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }}
        .pill {{ background: #e0f2fe; color: #075985; padding: 4px 10px; border-radius: 999px; font-size: 14px; }}
        .muted {{ color: #64748b; }}
        .notice {{ background: #ecfdf5; color: #166534; border: 1px solid #bbf7d0; padding: 12px; border-radius: 12px; }}
        .inline-form {{ display: flex; gap: 8px; flex-wrap: wrap; margin: 10px 0; }}
        .preview {{ max-width: 180px; max-height: 140px; object-fit: cover; border-radius: 12px; margin-top: 12px; border: 1px solid #e2e8f0; }}
      </style>
    </head>
    <body>
      <header>
        <h1>智慧校園失物招領系統</h1>
        <p>上傳圖片 → AI 標籤 → 管理覆核 → 公告搜尋</p>
      </header>
      <main>
        {f'<div class="notice">{_escape(message)}</div>' if message else ''}
        <section>
          <h2>上傳失物</h2>
          <form method="post" action="/upload" enctype="multipart/form-data" class="grid">
            <input name="image" type="file" accept="image/jpeg,image/png,image/webp" required>
            <input name="location" placeholder="地點，例如圖資大樓" required>
            <input name="floor" placeholder="樓層，例如 1F" required>
            <input name="actor" placeholder="上傳者，例如 student-001" value="anonymous">
            <label><input name="has_physical_item" type="checkbox" value="true"> 已送交實體失物招領區</label>
            <textarea name="description" placeholder="補充說明" required></textarea>
            <button type="submit">送出待審</button>
          </form>
        </section>

        <section>
          <h2>公告搜尋</h2>
          <form method="get" action="/" class="inline-form">
            <input name="keyword" placeholder="關鍵字" value="{_escape(keyword)}">
            <select name="label">
              <option value="">全部分類</option>
              {label_options}
            </select>
            <button type="submit">搜尋</button>
          </form>
          {public_cards or '<p class="muted">目前沒有符合條件的公告案件。</p>'}
        </section>

        <section>
          <h2>管理覆核</h2>
          <p class="muted">Demo 管理端：可覆核 AI 標籤、公告、退回待審、認領或下架。預設 token 為 demo-admin，可用 LOST_FOUND_ADMIN_TOKEN 覆蓋。</p>
          {admin_cards or '<p class="muted">目前沒有案件。</p>'}
        </section>
      </main>
    </body>
    </html>
    """


def create_app(
    *,
    settings: AppSettings | None = None,
    db_path: Path | str | None = None,
    storage_dir: Path | str | None = None,
    admin_token: str | None = None,
) -> FastAPI:
    app_settings = settings or load_settings()
    repo = CaseRepository(db_path or app_settings.db_path)
    upload_dir = Path(storage_dir or app_settings.storage_dir)
    upload_dir.mkdir(parents=True, exist_ok=True)
    web_app = FastAPI(title="智慧校園失物招領系統")
    web_app.state.repo = repo
    web_app.state.storage_dir = upload_dir
    web_app.state.admin_token = admin_token or app_settings.admin_token
    web_app.state.settings = app_settings
    web_app.mount("/uploads", StaticFiles(directory=upload_dir), name="uploads")

    @web_app.middleware("http")
    async def security_headers(request: Request, call_next: Any) -> Any:
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "same-origin"
        return response

    @web_app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {
            "status": "ok",
            "app": "campusfind-ai",
            "version": web_app.state.settings.app_version,
            "env": web_app.state.settings.app_env,
        }

    @web_app.get("/readyz")
    def readyz() -> dict[str, Any]:
        db_ok = repo.health_check()
        storage_ok = upload_dir.is_dir()
        if not db_ok or not storage_ok:
            raise HTTPException(
                status_code=503,
                detail={"database": db_ok, "storage": storage_ok},
            )
        return {
            "status": "ready",
            "database": True,
            "storage": True,
        }

    @web_app.get("/", response_class=HTMLResponse)
    def index(message: str = "", keyword: str = "", label: str = "") -> str:
        return _render_page(repo, message=message, keyword=keyword, label=label)

    @web_app.get("/api/cases")
    def api_cases(
        role: str = "public",
        keyword: str = "",
        label: str = "",
        admin_token: str = "",
    ) -> list[dict[str, Any]]:
        if role == "admin":
            _require_admin_token(admin_token, web_app.state.admin_token)
        all_cases = repo.list_cases()
        if label:
            cases = browse_by_label(all_cases, label, role=role)
        else:
            cases = search_cases(all_cases, keyword, role=role)
        return [_case_to_dict(case) for case in cases]

    @web_app.post("/upload")
    async def upload(
        image: UploadFile = File(...),
        location: str = Form(...),
        floor: str = Form(...),
        description: str = Form(...),
        actor: str = Form("anonymous"),
        has_physical_item: bool = Form(False),
    ) -> RedirectResponse:
        image_path = await _save_upload(
            image,
            upload_dir,
            allowed_image_types=web_app.state.settings.allowed_image_types,
            max_upload_bytes=web_app.state.settings.max_upload_bytes,
        )
        case = create_lost_item_case(
            case_id=repo.next_case_id(),
            image_path=image_path,
            location=location,
            floor=floor,
            description=description,
            actor=actor,
            has_physical_item=has_physical_item,
        )
        case = apply_ai_result(
            case,
            run_ai_inference(
                str(upload_dir / Path(image_path).name),
                backend=web_app.state.settings.ai_backend,
                source_hint=image.filename or image_path,
                model_path=web_app.state.settings.ai_model_path,
                device=web_app.state.settings.ai_device,
                min_confidence=web_app.state.settings.ai_confidence_threshold,
            ),
            actor="system",
        )
        repo.save_case(case)
        return RedirectResponse(
            url=f"/?message=上傳成功，{case.case_id} 已建立為待審",
            status_code=303,
        )

    @web_app.post("/cases/{case_id}/review")
    def review(
        case_id: str,
        approved: bool = Form(...),
        actor: str = Form("admin"),
        admin_token: str = Form(...),
        label: str | None = Form(None),
    ) -> RedirectResponse:
        _require_admin_token(admin_token, web_app.state.admin_token)
        case = review_case(_find_case(repo, case_id), actor=actor, approved=approved, label=label)
        repo.save_case(case)
        return RedirectResponse(url=f"/?message={case_id} 覆核完成", status_code=303)

    @web_app.post("/cases/{case_id}/status")
    def update_status(
        case_id: str,
        status: str = Form(...),
        actor: str = Form("admin"),
        admin_token: str = Form(...),
    ) -> RedirectResponse:
        _require_admin_token(admin_token, web_app.state.admin_token)
        case = change_case_status(_find_case(repo, case_id), status, actor=actor)
        repo.save_case(case)
        return RedirectResponse(url=f"/?message={case_id} 狀態已更新為 {status}", status_code=303)

    return web_app


app = create_app()
