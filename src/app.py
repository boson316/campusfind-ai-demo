from __future__ import annotations

import time
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import Any


PROJECT_TITLE = "智慧校園失物招領系統"

CASE_STATUSES = ("待審", "公告中", "已認領", "過期下架")
LOST_ITEM_LABELS = ("耳機", "錢包", "手機", "手錶", "背包", "證件", "未分類")
AI_BACKENDS = ("stub", "yolov8n")
DEFAULT_YOLO_MODEL_PATH = "yolov8n.pt"
DEFAULT_YOLO_DEVICE = "cpu"
DEFAULT_YOLO_CONFIDENCE_THRESHOLD = 0.25
YOLOV8N_COCO_TO_LOST_LABEL = {
    "backpack": "背包",
    "bag": "背包",
    "briefcase": "背包",
    "handbag": "背包",
    "suitcase": "背包",
    "cell phone": "手機",
    "mobile phone": "手機",
    "phone": "手機",
    "smartphone": "手機",
    "wallet": "錢包",
    "purse": "錢包",
    "headphone": "耳機",
    "headphones": "耳機",
    "earbud": "耳機",
    "earbuds": "耳機",
    "earphone": "耳機",
    "earphones": "耳機",
    "watch": "手錶",
    "clock": "手錶",
    "card": "證件",
    "id card": "證件",
    "student id": "證件",
    "student card": "證件",
}
REWARD_AMOUNT_TWD = 10
IMAGE_ONLY_RETENTION_DAYS = 21
PHYSICAL_ITEM_RETENTION_DAYS = 180
DOWNVOTE_FOLD_THRESHOLD = 5
UPLOAD_ABUSE_THRESHOLD = 10
CLAIM_ABUSE_THRESHOLD = 2


@dataclass(frozen=True)
class AuditRecord:
    action: str
    actor: str
    at: str
    note: str = ""


@dataclass(frozen=True)
class AiInferenceRecord:
    output: dict[str, Any]
    model_version: str
    inference_ms: float
    manual_review_required: bool
    sensitive_flags: tuple[str, ...] = ()


@dataclass(frozen=True)
class LostItemCase:
    case_id: str
    image_path: str
    location: str
    floor: str
    description: str
    status: str = "待審"
    has_physical_item: bool = False
    label: str = "未分類"
    confidence: float = 0.0
    is_lost_item: bool = False
    model_version: str = ""
    inference_ms: float = 0.0
    manual_review_required: bool = False
    sensitive_flags: tuple[str, ...] = ()
    audit_log: tuple[AuditRecord, ...] = ()


def project_summary() -> dict[str, Any]:
    return {
        "title": PROJECT_TITLE,
        "modules": [
            "雲端上傳",
            "YOLOv8n 圖片標籤",
            "分類與關鍵字搜尋",
            "管理審核",
            "隱私與保存期限治理",
            "獎勵防弊",
        ],
        "statuses": list(CASE_STATUSES),
        "retention_days": {
            "physical_item": PHYSICAL_ITEM_RETENTION_DAYS,
            "image_only": IMAGE_ONLY_RETENTION_DAYS,
        },
    }


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime())


def _missing_required_fields(fields: dict[str, str]) -> list[str]:
    return [field for field, value in fields.items() if not str(value).strip()]


def _audit(action: str, actor: str, at: str | None = None, note: str = "") -> AuditRecord:
    return AuditRecord(action=action, actor=actor, at=at or _now(), note=note)


def create_lost_item_case(
    *,
    case_id: str = "case-0001",
    image_path: str,
    location: str,
    floor: str,
    description: str,
    actor: str = "anonymous",
    has_physical_item: bool = False,
    at: str | None = None,
) -> LostItemCase:
    required_fields = {
        "image_path": image_path,
        "location": location,
        "floor": floor,
        "description": description,
    }
    missing = _missing_required_fields(required_fields)
    if missing:
        raise ValueError(f"missing required fields: {', '.join(missing)}")
    return LostItemCase(
        case_id=case_id,
        image_path=image_path,
        location=location,
        floor=floor,
        description=description,
        has_physical_item=has_physical_item,
        audit_log=(_audit("upload", actor, at),),
    )


def upload_lost_item(
    *,
    image_path: str,
    location: str,
    floor: str,
    description: str,
    actor: str = "anonymous",
    has_physical_item: bool = False,
) -> dict[str, Any]:
    fields = {
        "image_path": image_path,
        "location": location,
        "floor": floor,
        "description": description,
    }
    missing = _missing_required_fields(fields)
    if missing:
        return {
            "ok": False,
            "message": f"缺少必要欄位: {', '.join(missing)}",
            "missing": missing,
        }

    case = create_lost_item_case(
        image_path=image_path,
        location=location,
        floor=floor,
        description=description,
        actor=actor,
        has_physical_item=has_physical_item,
    )
    return {
        "ok": True,
        "message": "上傳成功，案件已建立為待審",
        "case": case,
    }


def ai_label_stub(image_path: str) -> dict[str, Any]:
    """Deterministic stub that preserves the future YOLOv8n output shape."""
    normalized = image_path.lower()
    keyword_to_label = {
        "earbud": "耳機",
        "headphone": "耳機",
        "wallet": "錢包",
        "phone": "手機",
        "watch": "手錶",
        "bag": "背包",
        "id": "證件",
        "student": "證件",
        "card": "證件",
    }
    label = next((value for key, value in keyword_to_label.items() if key in normalized), "未分類")
    return {
        "label": label,
        "confidence": 0.95 if label != "未分類" else 0.5,
        "is_lost_item": True,
    }


def detect_sensitive_flags(*texts: str) -> tuple[str, ...]:
    normalized = " ".join(texts).lower()
    keyword_to_flag = {
        "student_id": "student_id",
        "學生證": "student_id",
        "身分證": "national_id",
        "身份證": "national_id",
        "身分字號": "national_id",
        "身份字號": "national_id",
        "national_id": "national_id",
        "face": "face",
        "臉": "face",
    }
    flags = [flag for keyword, flag in keyword_to_flag.items() if keyword in normalized]
    return tuple(dict.fromkeys(flags))


def run_ai_inference_stub(
    image_path: str,
    *,
    model_version: str = "yolov8n-deterministic-stub",
    inference_ms: float = 1.0,
) -> AiInferenceRecord:
    output = ai_label_stub(image_path)
    sensitive_flags = detect_sensitive_flags(image_path)
    manual_review_required = (
        output["confidence"] < 0.7
        or not output["is_lost_item"]
        or bool(sensitive_flags)
    )
    return AiInferenceRecord(
        output=output,
        model_version=model_version,
        inference_ms=inference_ms,
        manual_review_required=manual_review_required,
        sensitive_flags=sensitive_flags,
    )


def _numeric_list(value: Any, *, cast: type[float] | type[int]) -> list[Any]:
    # Ultralytics may return tensors on cpu/cuda; convert to host scalars for persistence.
    if value is None:
        return []
    if hasattr(value, "detach"):
        value = value.detach().cpu()
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, (int, float)):
        return [cast(value)]
    return [cast(item) for item in value]


def _best_yolo_detection(result: Any, *, min_confidence: float) -> dict[str, Any]:
    boxes = getattr(result, "boxes", None)
    if boxes is None:
        return {"label": "未分類", "confidence": 0.0, "is_lost_item": False}

    class_ids = _numeric_list(getattr(boxes, "cls", []), cast=int)
    confidences = _numeric_list(getattr(boxes, "conf", []), cast=float)
    names = getattr(result, "names", {}) or {}
    mapped: list[tuple[str, float]] = []
    unmapped: list[float] = []

    for class_id, confidence in zip(class_ids, confidences):
        if confidence < min_confidence:
            continue
        raw_label = str(names.get(class_id, class_id)).strip().lower()
        label = YOLOV8N_COCO_TO_LOST_LABEL.get(raw_label)
        if label is None:
            unmapped.append(confidence)
            continue
        mapped.append((label, confidence))

    if mapped:
        label, confidence = max(mapped, key=lambda item: item[1])
        return {"label": label, "confidence": round(confidence, 4), "is_lost_item": True}
    if unmapped:
        return {"label": "未分類", "confidence": round(max(unmapped), 4), "is_lost_item": False}
    return {"label": "未分類", "confidence": 0.0, "is_lost_item": False}


@lru_cache(maxsize=4)
def _load_yolov8n_model(model_path: str, device: str) -> Any:
    try:
        from ultralytics import YOLO
    except ImportError as exc:  # pragma: no cover - exercised by deployment config.
        raise RuntimeError(
            "YOLOv8n backend requires Ultralytics. Install it with: "
            "pip install -r requirements-yolo.txt"
        ) from exc

    model = YOLO(model_path)
    if hasattr(model, "to"):
        model.to(device)
    return model


def run_yolov8n_inference(
    image_path: str,
    *,
    model_path: str = DEFAULT_YOLO_MODEL_PATH,
    device: str = DEFAULT_YOLO_DEVICE,
    min_confidence: float = DEFAULT_YOLO_CONFIDENCE_THRESHOLD,
    inference_ms: float | None = None,
) -> AiInferenceRecord:
    started = time.perf_counter()
    model = _load_yolov8n_model(model_path, device)
    results = model(str(Path(image_path)), verbose=False, device=device)
    result = results[0] if results else None
    output = (
        _best_yolo_detection(result, min_confidence=min_confidence)
        if result is not None
        else {"label": "未分類", "confidence": 0.0, "is_lost_item": False}
    )
    elapsed_ms = inference_ms if inference_ms is not None else (time.perf_counter() - started) * 1000
    sensitive_flags = detect_sensitive_flags(image_path)
    manual_review_required = (
        output["confidence"] < 0.7
        or not output["is_lost_item"]
        or bool(sensitive_flags)
    )
    return AiInferenceRecord(
        output=output,
        model_version=f"yolov8n-ultralytics:{Path(model_path).name}:{device}",
        inference_ms=round(elapsed_ms, 3),
        manual_review_required=manual_review_required,
        sensitive_flags=sensitive_flags,
    )


def run_ai_inference(
    image_path: str,
    *,
    backend: str = "stub",
    source_hint: str | None = None,
    model_path: str = DEFAULT_YOLO_MODEL_PATH,
    device: str = DEFAULT_YOLO_DEVICE,
    min_confidence: float = DEFAULT_YOLO_CONFIDENCE_THRESHOLD,
    inference_ms: float | None = None,
) -> AiInferenceRecord:
    normalized_backend = backend.strip().lower()
    if normalized_backend == "stub":
        return run_ai_inference_stub(
            source_hint or image_path,
            inference_ms=1.0 if inference_ms is None else inference_ms,
        )
    if normalized_backend == "yolov8n":
        return run_yolov8n_inference(
            image_path,
            model_path=model_path,
            device=device,
            min_confidence=min_confidence,
            inference_ms=inference_ms,
        )
    raise ValueError(f"invalid AI backend: {backend}")


def apply_ai_result(
    case: LostItemCase,
    result: AiInferenceRecord,
    *,
    actor: str,
    at: str | None = None,
) -> LostItemCase:
    return replace(
        case,
        label=result.output["label"],
        confidence=result.output["confidence"],
        is_lost_item=result.output["is_lost_item"],
        model_version=result.model_version,
        inference_ms=result.inference_ms,
        manual_review_required=result.manual_review_required,
        sensitive_flags=result.sensitive_flags,
        audit_log=case.audit_log + (_audit("ai_inference", actor, at),),
    )


def change_case_status(
    case: LostItemCase,
    status: str,
    *,
    actor: str,
    at: str | None = None,
) -> LostItemCase:
    if status not in CASE_STATUSES:
        raise ValueError(f"invalid status: {status}")

    action = {
        "已認領": "claim",
        "過期下架": "archive",
    }.get(status, "status_change")
    return replace(
        case,
        status=status,
        audit_log=case.audit_log + (_audit(action, actor, at, note=f"{case.status}->{status}"),),
    )


def review_case(
    case: LostItemCase,
    *,
    actor: str,
    approved: bool,
    label: str | None = None,
    at: str | None = None,
) -> LostItemCase:
    if label is not None and label not in LOST_ITEM_LABELS:
        raise ValueError(f"invalid label: {label}")
    next_status = "公告中" if approved else "待審"
    return replace(
        case,
        status=next_status,
        label=label or case.label,
        manual_review_required=not approved,
        audit_log=case.audit_log + (_audit("review", actor, at),),
    )


def visible_cases(cases: list[LostItemCase], *, role: str = "public") -> list[LostItemCase]:
    if role == "admin":
        return list(cases)
    return [case for case in cases if case.status == "公告中"]


def browse_by_label(
    cases: list[LostItemCase],
    label: str,
    *,
    role: str = "public",
) -> list[LostItemCase]:
    return [case for case in visible_cases(cases, role=role) if case.label == label]


def search_cases(
    cases: list[LostItemCase],
    keyword: str,
    *,
    role: str = "public",
) -> list[LostItemCase]:
    normalized = keyword.strip().lower()
    if not normalized:
        return visible_cases(cases, role=role)
    results: list[LostItemCase] = []
    for case in visible_cases(cases, role=role):
        haystack = " ".join([case.location, case.floor, case.description, case.label]).lower()
        if normalized in haystack:
            results.append(case)
    return results


def retention_days(*, has_physical_item: bool) -> int:
    return PHYSICAL_ITEM_RETENTION_DAYS if has_physical_item else IMAGE_ONLY_RETENTION_DAYS


def expire_case_if_needed(
    case: LostItemCase,
    *,
    age_days: int,
    actor: str,
    at: str | None = None,
) -> LostItemCase:
    if age_days <= retention_days(has_physical_item=case.has_physical_item):
        return case
    return change_case_status(case, "過期下架", actor=actor, at=at)


def privacy_action_for_upload(image_path: str, description: str) -> dict[str, Any]:
    flags = detect_sensitive_flags(image_path, description)
    public_display = "可公告"
    action = "無需遮蔽"
    if flags:
        action = "遮蔽後人工覆核"
        public_display = "遮蔽後公告"
    if {"student_id", "national_id"} & set(flags):
        action = "交由校方處理"
        public_display = "校方處理"
    return {
        "sensitive_flags": list(flags),
        "manual_review_required": bool(flags),
        "action": action,
        "public_display": public_display,
    }


def merge_cases(
    primary: LostItemCase,
    duplicate: LostItemCase,
    *,
    actor: str,
    at: str | None = None,
) -> LostItemCase:
    note = f"merged duplicate case: {duplicate.case_id}"
    return replace(
        primary,
        audit_log=primary.audit_log + (_audit("merge", actor, at, note=note),),
    )


def issue_reward_decision(
    finder_id: str,
    year_month: str,
    reward_history: list[dict[str, str]],
    *,
    identity_verified: bool,
) -> dict[str, Any]:
    if not identity_verified:
        return {
            "eligible": False,
            "amount_twd": 0,
            "reason": "需驗證學生證、身分證或其他身分證明",
        }
    already_claimed = any(
        item.get("finder_id") == finder_id and item.get("year_month") == year_month
        for item in reward_history
    )
    if already_claimed:
        return {
            "eligible": False,
            "amount_twd": 0,
            "reason": "每人每月最多領取一次合作社 10 元禮券",
        }
    return {
        "eligible": True,
        "amount_twd": REWARD_AMOUNT_TWD,
        "reason": "符合本月拾獲獎勵資格",
    }


def claim_fee_decision(
    owner_id: str,
    claim_year: str,
    claim_history: list[dict[str, str]],
    *,
    identity_verified: bool,
) -> dict[str, Any]:
    if not identity_verified:
        return {
            "allowed": False,
            "fee_twd": 0,
            "reason": "領回遺失物需先驗證身分證明",
        }
    prior_claims = [
        item
        for item in claim_history
        if item.get("owner_id") == owner_id and item.get("claimed_at", "").startswith(claim_year)
    ]
    fee = REWARD_AMOUNT_TWD if prior_claims else 0
    return {
        "allowed": True,
        "fee_twd": fee,
        "reason": "一年內第二次以上領回需支付 10 元" if fee else "一年內第一次領回免費",
    }


def moderate_public_display(*, warning: bool, downvotes: int) -> dict[str, Any]:
    folded = downvotes >= DOWNVOTE_FOLD_THRESHOLD
    return {
        "warning": "此圖片可能有潛在爭議，請以校方覆核結果為準" if warning else "",
        "folded": folded,
        "display_days": 7 if folded else IMAGE_ONLY_RETENTION_DAYS,
    }


def flag_abnormal_user(*, uploads_count: int, claims_count: int) -> dict[str, Any]:
    reasons: list[str] = []
    if uploads_count > UPLOAD_ABUSE_THRESHOLD:
        reasons.append("upload_frequency")
    if claims_count > CLAIM_ABUSE_THRESHOLD:
        reasons.append("claim_frequency")
    return {
        "abnormal": bool(reasons),
        "reasons": reasons,
    }
