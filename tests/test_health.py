from __future__ import annotations

from pathlib import Path

import pytest

from app import (
    ai_label_stub,
    apply_ai_result,
    browse_by_label,
    change_case_status,
    claim_fee_decision,
    create_lost_item_case,
    expire_case_if_needed,
    flag_abnormal_user,
    issue_reward_decision,
    merge_cases,
    moderate_public_display,
    privacy_action_for_upload,
    project_summary,
    retention_days,
    review_case,
    run_ai_inference,
    run_ai_inference_stub,
    run_yolov8n_inference,
    search_cases,
    upload_lost_item,
)


def test_project_summary_matches_lost_and_found_domain() -> None:
    summary = project_summary()

    assert summary["title"] == "智慧校園失物招領系統"
    assert "YOLOv8n 圖片標籤" in summary["modules"]
    assert summary["statuses"] == ["待審", "公告中", "已認領", "過期下架"]


def test_create_lost_item_case_starts_as_pending_review() -> None:
    case = create_lost_item_case(
        case_id="case-wallet",
        image_path="uploads/wallet.jpg",
        location="圖資大樓",
        floor="1F",
        description="服務台附近拾獲黑色錢包",
        actor="student-001",
    )

    assert case.status == "待審"
    assert case.location == "圖資大樓"
    assert case.audit_log[-1].action == "upload"
    assert case.audit_log[-1].actor == "student-001"


def test_create_lost_item_case_requires_upload_fields() -> None:
    with pytest.raises(ValueError, match="image_path"):
        create_lost_item_case(
            image_path="",
            location="圖資大樓",
            floor="1F",
            description="服務台附近拾獲黑色錢包",
        )


def test_upload_lost_item_returns_success_and_failure_feedback() -> None:
    success = upload_lost_item(
        image_path="uploads/headphone.jpg",
        location="教穡大樓",
        floor="2F",
        description="走廊拾獲耳機",
        actor="student-002",
    )
    failure = upload_lost_item(
        image_path="",
        location="教穡大樓",
        floor="2F",
        description="走廊拾獲耳機",
    )

    assert success["ok"] is True
    assert success["case"].status == "待審"
    assert "待審" in success["message"]
    assert failure == {
        "ok": False,
        "message": "缺少必要欄位: image_path",
        "missing": ["image_path"],
    }


def test_ai_label_stub_preserves_yolov8n_output_shape() -> None:
    result = ai_label_stub("uploads/student_id.jpg")

    assert result == {
        "label": "證件",
        "confidence": 0.95,
        "is_lost_item": True,
    }


def test_ai_inference_records_model_time_and_review_reason() -> None:
    result = run_ai_inference_stub("uploads/unknown_face.jpg", inference_ms=12.5)

    assert result.output == {
        "label": "未分類",
        "confidence": 0.5,
        "is_lost_item": True,
    }
    assert result.model_version == "yolov8n-deterministic-stub"
    assert result.inference_ms == 12.5
    assert result.manual_review_required is True
    assert "face" in result.sensitive_flags


def test_ai_inference_dispatcher_uses_source_hint_for_stub() -> None:
    result = run_ai_inference(
        "storage/uploads/uuid.jpg",
        backend="stub",
        source_hint="wallet.jpg",
    )

    assert result.output["label"] == "錢包"
    assert result.model_version == "yolov8n-deterministic-stub"


def test_yolov8n_inference_maps_model_output_without_downloading(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    image_path = tmp_path / "phone.jpg"
    image_path.write_bytes(b"fake-image")

    class FakeBoxes:
        cls = [0, 1]
        conf = [0.92, 0.88]

    class FakeResult:
        names = {0: "person", 1: "cell phone"}
        boxes = FakeBoxes()

    class FakeModel:
        def to(self, device: str) -> "FakeModel":
            assert device == "cpu"
            return self

        def __call__(self, path: str, *, verbose: bool, device: str) -> list[FakeResult]:
            assert path == str(image_path)
            assert verbose is False
            assert device == "cpu"
            return [FakeResult()]

    monkeypatch.setattr("app._load_yolov8n_model", lambda model_path, device: FakeModel())

    result = run_yolov8n_inference(str(image_path), inference_ms=23.5)

    assert result.output == {
        "label": "手機",
        "confidence": 0.88,
        "is_lost_item": True,
    }
    assert result.model_version == "yolov8n-ultralytics:yolov8n.pt:cpu"
    assert result.inference_ms == 23.5
    assert result.manual_review_required is False


def test_reviewed_public_cases_support_label_browsing_and_keyword_search() -> None:
    wallet = create_lost_item_case(
        case_id="case-wallet",
        image_path="uploads/wallet.jpg",
        location="圖資大樓",
        floor="1F",
        description="服務台附近拾獲黑色錢包",
    )
    phone = create_lost_item_case(
        case_id="case-phone",
        image_path="uploads/phone.jpg",
        location="教穡大樓",
        floor="3F",
        description="教室拾獲手機",
    )

    wallet = apply_ai_result(wallet, run_ai_inference_stub(wallet.image_path), actor="system")
    phone = apply_ai_result(phone, run_ai_inference_stub(phone.image_path), actor="system")
    wallet = review_case(wallet, actor="admin", approved=True)

    assert browse_by_label([wallet, phone], "錢包") == [wallet]
    assert search_cases([wallet, phone], "服務台") == [wallet]
    assert search_cases([wallet, phone], "教室") == []


def test_status_changes_are_validated_and_audited() -> None:
    case = create_lost_item_case(
        image_path="uploads/bag.jpg",
        location="綜合大樓",
        floor="B1",
        description="拾獲背包",
    )

    published = change_case_status(case, "公告中", actor="admin", at="2026-05-19T10:00:00")
    claimed = change_case_status(published, "已認領", actor="staff", at="2026-05-20T10:00:00")

    assert claimed.status == "已認領"
    assert [record.action for record in claimed.audit_log] == ["upload", "status_change", "claim"]
    assert claimed.audit_log[-1].at == "2026-05-20T10:00:00"
    with pytest.raises(ValueError, match="invalid status"):
        change_case_status(case, "刪除", actor="admin")


def test_retention_privacy_review_merge_and_expiry_governance() -> None:
    case = create_lost_item_case(
        image_path="uploads/student_id_card.jpg",
        location="行政大樓",
        floor="1F",
        description="疑似學生證，含身分字號",
        has_physical_item=False,
    )
    duplicate = create_lost_item_case(
        case_id="case-duplicate",
        image_path="uploads/student_id_card_2.jpg",
        location="行政大樓",
        floor="1F",
        description="同一張學生證",
    )

    privacy = privacy_action_for_upload(case.image_path, case.description)
    merged = merge_cases(case, duplicate, actor="staff")
    expired = expire_case_if_needed(merged, age_days=22, actor="system")

    assert retention_days(has_physical_item=True) == 180
    assert retention_days(has_physical_item=False) == 21
    assert privacy["public_display"] == "校方處理"
    assert privacy["manual_review_required"] is True
    assert "national_id" in privacy["sensitive_flags"]
    assert merged.audit_log[-1].action == "merge"
    assert expired.status == "過期下架"
    assert expired.audit_log[-1].action == "archive"


def test_reward_abuse_guards_identity_fee_warning_fold_and_abnormal_flags() -> None:
    reward_history = [{"finder_id": "finder-1", "year_month": "2026-05"}]
    claim_history = [
        {"owner_id": "owner-1", "claimed_at": "2026-01-10"},
        {"owner_id": "owner-1", "claimed_at": "2026-03-05"},
    ]

    assert issue_reward_decision("finder-2", "2026-05", [], identity_verified=True)["eligible"] is True
    assert issue_reward_decision("finder-1", "2026-05", reward_history, identity_verified=True)[
        "eligible"
    ] is False
    assert issue_reward_decision("finder-3", "2026-05", [], identity_verified=False)[
        "reason"
    ] == "需驗證學生證、身分證或其他身分證明"
    assert claim_fee_decision("owner-1", "2026", claim_history, identity_verified=True)["fee_twd"] == 10
    assert moderate_public_display(warning=True, downvotes=8) == {
        "warning": "此圖片可能有潛在爭議，請以校方覆核結果為準",
        "folded": True,
        "display_days": 7,
    }
    assert flag_abnormal_user(uploads_count=12, claims_count=3) == {
        "abnormal": True,
        "reasons": ["upload_frequency", "claim_frequency"],
    }
