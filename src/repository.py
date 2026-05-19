from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

try:
    from .app import AuditRecord, LostItemCase
except ImportError:  # pragma: no cover - supports tests that add src/ to sys.path.
    from app import AuditRecord, LostItemCase


class CaseRepository:
    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_db()

    def init_db(self) -> None:
        with closing(self._connect()) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS cases (
                    case_id TEXT PRIMARY KEY,
                    image_path TEXT NOT NULL,
                    location TEXT NOT NULL,
                    floor TEXT NOT NULL,
                    description TEXT NOT NULL,
                    status TEXT NOT NULL,
                    has_physical_item INTEGER NOT NULL,
                    label TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    is_lost_item INTEGER NOT NULL,
                    model_version TEXT NOT NULL,
                    inference_ms REAL NOT NULL,
                    manual_review_required INTEGER NOT NULL,
                    sensitive_flags TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS audit_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    case_id TEXT NOT NULL,
                    action TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    at TEXT NOT NULL,
                    note TEXT NOT NULL,
                    FOREIGN KEY (case_id) REFERENCES cases(case_id)
                )
                """
            )
            conn.commit()

    def save_case(self, case: LostItemCase) -> None:
        with closing(self._connect()) as conn:
            conn.execute(
                """
                INSERT INTO cases (
                    case_id,
                    image_path,
                    location,
                    floor,
                    description,
                    status,
                    has_physical_item,
                    label,
                    confidence,
                    is_lost_item,
                    model_version,
                    inference_ms,
                    manual_review_required,
                    sensitive_flags
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(case_id) DO UPDATE SET
                    image_path = excluded.image_path,
                    location = excluded.location,
                    floor = excluded.floor,
                    description = excluded.description,
                    status = excluded.status,
                    has_physical_item = excluded.has_physical_item,
                    label = excluded.label,
                    confidence = excluded.confidence,
                    is_lost_item = excluded.is_lost_item,
                    model_version = excluded.model_version,
                    inference_ms = excluded.inference_ms,
                    manual_review_required = excluded.manual_review_required,
                    sensitive_flags = excluded.sensitive_flags
                """,
                (
                    case.case_id,
                    case.image_path,
                    case.location,
                    case.floor,
                    case.description,
                    case.status,
                    int(case.has_physical_item),
                    case.label,
                    case.confidence,
                    int(case.is_lost_item),
                    case.model_version,
                    case.inference_ms,
                    int(case.manual_review_required),
                    json.dumps(list(case.sensitive_flags), ensure_ascii=False),
                ),
            )
            conn.execute("DELETE FROM audit_logs WHERE case_id = ?", (case.case_id,))
            conn.executemany(
                """
                INSERT INTO audit_logs (case_id, action, actor, at, note)
                VALUES (?, ?, ?, ?, ?)
                """,
                [
                    (case.case_id, record.action, record.actor, record.at, record.note)
                    for record in case.audit_log
                ],
            )
            conn.commit()

    def get_case(self, case_id: str) -> LostItemCase | None:
        with closing(self._connect()) as conn:
            row = conn.execute("SELECT * FROM cases WHERE case_id = ?", (case_id,)).fetchone()
            if row is None:
                return None
            audit_rows = conn.execute(
                "SELECT action, actor, at, note FROM audit_logs WHERE case_id = ? ORDER BY id",
                (case_id,),
            ).fetchall()
        return self._row_to_case(row, audit_rows)

    def list_cases(self) -> list[LostItemCase]:
        with closing(self._connect()) as conn:
            rows = conn.execute("SELECT * FROM cases ORDER BY case_id").fetchall()
            audit_by_case = {
                row["case_id"]: conn.execute(
                    "SELECT action, actor, at, note FROM audit_logs WHERE case_id = ? ORDER BY id",
                    (row["case_id"],),
                ).fetchall()
                for row in rows
            }
        return [self._row_to_case(row, audit_by_case[row["case_id"]]) for row in rows]

    def next_case_id(self) -> str:
        with closing(self._connect()) as conn:
            row = conn.execute(
                """
                SELECT COALESCE(MAX(CAST(SUBSTR(case_id, 6) AS INTEGER)), 0) + 1 AS next_id
                FROM cases
                WHERE case_id LIKE 'case-%'
                """
            ).fetchone()
        return f"case-{int(row['next_id']):04d}"

    def health_check(self) -> bool:
        with closing(self._connect()) as conn:
            row = conn.execute("SELECT 1 AS ok").fetchone()
        return bool(row and row["ok"] == 1)

    def clear(self) -> None:
        with closing(self._connect()) as conn:
            conn.execute("DELETE FROM audit_logs")
            conn.execute("DELETE FROM cases")
            conn.commit()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _row_to_case(
        self,
        row: sqlite3.Row,
        audit_rows: list[sqlite3.Row],
    ) -> LostItemCase:
        audit_log = tuple(
            AuditRecord(
                action=audit_row["action"],
                actor=audit_row["actor"],
                at=audit_row["at"],
                note=audit_row["note"],
            )
            for audit_row in audit_rows
        )
        sensitive_flags: Any = json.loads(row["sensitive_flags"])
        return LostItemCase(
            case_id=row["case_id"],
            image_path=row["image_path"],
            location=row["location"],
            floor=row["floor"],
            description=row["description"],
            status=row["status"],
            has_physical_item=bool(row["has_physical_item"]),
            label=row["label"],
            confidence=float(row["confidence"]),
            is_lost_item=bool(row["is_lost_item"]),
            model_version=row["model_version"],
            inference_ms=float(row["inference_ms"]),
            manual_review_required=bool(row["manual_review_required"]),
            sensitive_flags=tuple(str(flag) for flag in sensitive_flags),
            audit_log=audit_log,
        )
