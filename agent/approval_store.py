from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import json
import sqlite3


VALID_APPROVAL_STATUSES = {
    "pending",
    "executing",
    "approved",
    "failed",
    "rejected",
}


@dataclass(frozen=True)
class ApprovalEntry:
    approval_id: str
    tool: str
    arguments: dict[str, Any]
    risk: str
    status: str
    result: dict[str, Any] | None
    created_at: str
    updated_at: str
    # The Janus account that proposed the action; its own connections run it.
    # None for an approval stored before owners were recorded.
    owner: str | None = None
    # The exact durable request whose one-time provider credential may be used.
    submission_id: str | None = None


class ApprovalStore:
    """
    Durable local approval store.

    Approval actions are persisted before execution so that an
    AI process restart does not lose pending approvals.

    State machine:

        pending -> rejected
          |
          v
        executing -> approved / failed

    An approval left in "executing" after a process crash is
    intentionally NOT returned to "pending" automatically.

    The side effect may already have happened, so automatic
    re-execution would be unsafe.
    """

    def __init__(
        self,
        path: str | Path,
    ) -> None:
        self.path = Path(path)

    # ============================================================
    # Initialization
    # ============================================================

    def initialize(self) -> None:
        self.path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with self._connect() as connection:
            # SQLite does not implicitly begin a transaction for DDL. Hold the
            # writer claim across inspection, copy and replacement so another
            # process can neither migrate nor decide an approval midway.
            connection.execute("BEGIN IMMEDIATE")
            existing = connection.execute(
                "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'approvals'"
            ).fetchone()
            if existing is None:
                self._create_table(connection, "approvals")
            elif "'rejected'" not in existing["sql"]:
                self._migrate_rejection_constraint(connection)
            columns = {row["name"] for row in connection.execute("PRAGMA table_info(approvals)")}
            if "owner" not in columns:
                # Added after the first release; existing rows keep no owner.
                connection.execute("ALTER TABLE approvals ADD COLUMN owner TEXT")
            if "submission_id" not in columns:
                connection.execute("ALTER TABLE approvals ADD COLUMN submission_id TEXT")

    @staticmethod
    def _create_table(connection: sqlite3.Connection, name: str) -> None:
        if name not in {"approvals", "approvals_with_rejection"}:
            raise ValueError("Invalid approval table name")
        connection.execute(
            f"""
            CREATE TABLE {name} (
                approval_id TEXT PRIMARY KEY,
                tool TEXT NOT NULL,
                arguments TEXT NOT NULL,
                risk TEXT NOT NULL,
                status TEXT NOT NULL,
                result TEXT,
                created_at TEXT NOT NULL
                    DEFAULT CURRENT_TIMESTAMP,
                updated_at TEXT NOT NULL
                    DEFAULT CURRENT_TIMESTAMP,
                owner TEXT,
                submission_id TEXT,

                CHECK (
                    status IN (
                        'pending',
                        'executing',
                        'approved',
                        'failed',
                        'rejected'
                    )
                )
            )
            """
        )

    def _migrate_rejection_constraint(self, connection: sqlite3.Connection) -> None:
        # Rebuilding is required to extend an existing SQLite CHECK. Keep raw
        # stored JSON and timestamps byte-for-byte, including executing rows
        # whose side effects may already have happened. DDL and row copying are
        # one transaction; a crash leaves either the old or the complete table.
        dependent_schema = connection.execute(
            """
            SELECT sql FROM sqlite_master
            WHERE tbl_name = 'approvals' AND type IN ('index', 'trigger')
              AND sql IS NOT NULL
            """
        ).fetchall()
        prior_columns = {row["name"] for row in connection.execute("PRAGMA table_info(approvals)")}
        columns = ["approval_id", "tool", "arguments", "risk", "status", "result", "created_at", "updated_at"]
        columns.extend(name for name in ("owner", "submission_id") if name in prior_columns)
        names = ", ".join(columns)
        self._create_table(connection, "approvals_with_rejection")
        connection.execute(
            f"INSERT INTO approvals_with_rejection ({names}) SELECT {names} FROM approvals"
        )
        connection.execute("DROP TABLE approvals")
        connection.execute("ALTER TABLE approvals_with_rejection RENAME TO approvals")
        for definition in dependent_schema:
            connection.execute(definition["sql"])

    # ============================================================
    # Create
    # ============================================================

    def create(
        self,
        approval_id: str,
        tool: str,
        arguments: dict[str, Any],
        risk: str,
        owner: str | None = None,
        submission_id: str | None = None,
    ) -> ApprovalEntry:
        if not approval_id:
            raise ValueError(
                "approval_id must not be empty"
            )

        if not tool:
            raise ValueError(
                "tool must not be empty"
            )

        if not isinstance(
            arguments,
            dict,
        ):
            raise ValueError(
                "arguments must be a dict"
            )

        if not risk:
            raise ValueError(
                "risk must not be empty"
            )

        encoded_arguments = (
            self._encode_object(
                arguments
            )
        )

        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO approvals (
                    approval_id,
                    tool,
                    arguments,
                    risk,
                    status,
                    result,
                    owner,
                    submission_id
                )
                VALUES (?, ?, ?, ?, 'pending', NULL, ?, ?)
                """,
                (
                    approval_id,
                    tool,
                    encoded_arguments,
                    risk,
                    owner,
                    submission_id,
                ),
            )

        approval = self.get(
            approval_id
        )

        if approval is None:
            raise RuntimeError(
                "approval disappeared after creation"
            )

        return approval

    # ============================================================
    # Read
    # ============================================================

    def get(
        self,
        approval_id: str,
    ) -> ApprovalEntry | None:
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT
                    approval_id,
                    tool,
                    arguments,
                    risk,
                    status,
                    result,
                    created_at,
                    updated_at,
                    owner,
                    submission_id
                FROM approvals
                WHERE approval_id = ?
                """,
                (
                    approval_id,
                ),
            ).fetchone()

        if row is None:
            return None

        return self._row_to_entry(
            row
        )

    def list_pending(
        self,
    ) -> list[ApprovalEntry]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT
                    approval_id,
                    tool,
                    arguments,
                    risk,
                    status,
                    result,
                    created_at,
                    updated_at,
                    owner,
                    submission_id
                FROM approvals
                WHERE status = 'pending'
                ORDER BY created_at ASC
                """
            ).fetchall()

        return [
            self._row_to_entry(row)
            for row in rows
        ]

    def list_executing(
        self,
    ) -> list[ApprovalEntry]:
        """Approvals claimed for execution whose outcome was never
        finished (agent/approval_reconcile.py settles them from the
        provider's read-back)."""
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT
                    approval_id,
                    tool,
                    arguments,
                    risk,
                    status,
                    result,
                    created_at,
                    updated_at,
                    owner,
                    submission_id
                FROM approvals
                WHERE status = 'executing'
                ORDER BY created_at ASC
                """
            ).fetchall()

        return [
            self._row_to_entry(row)
            for row in rows
        ]

    # ============================================================
    # Execution claim
    # ============================================================

    def claim_for_execution(
        self,
        approval_id: str,
    ) -> bool:
        """
        Atomically transition:

            pending -> executing

        Returns True only for the caller that successfully
        claimed the approval.

        A concurrent caller receives False and must inspect the
        persisted state instead of executing the mutation.
        """

        with self._connect() as connection:
            cursor = connection.execute(
                """
                UPDATE approvals
                SET
                    status = 'executing',
                    updated_at = CURRENT_TIMESTAMP
                WHERE approval_id = ?
                  AND status = 'pending'
                """,
                (
                    approval_id,
                ),
            )

            return cursor.rowcount == 1

    def reject_pending(self, approval_id: str) -> bool:
        """Compete with execution for the pending state without touching tools.

        Only one of pending -> rejected and pending -> executing may win,
        including callers using different store instances or processes.
        """
        with self._connect() as connection:
            cursor = connection.execute(
                """
                UPDATE approvals
                SET status = 'rejected', updated_at = CURRENT_TIMESTAMP
                WHERE approval_id = ? AND status = 'pending'
                """,
                (approval_id,),
            )
            return cursor.rowcount == 1

    # ============================================================
    # Unresolved execution evidence
    # ============================================================

    def record_execution_result(
        self,
        approval_id: str,
        result: dict[str, Any],
    ) -> ApprovalEntry:
        """
        Persist provider execution evidence while intentionally
        keeping the approval in ``executing`` state.

        This is used when a remote side-effect outcome is ambiguous.

        The approval MUST NOT return to ``pending`` because the
        side effect may already have happened.

        The approval MUST NOT become ``failed`` because failure of
        the remote mutation has not been proven.
        """

        if not isinstance(
            result,
            dict,
        ):
            raise ValueError(
                "result must be a dict"
            )

        encoded_result = (
            self._encode_object(
                result
            )
        )

        with self._connect() as connection:
            cursor = connection.execute(
                """
                UPDATE approvals
                SET
                    result = ?,
                    updated_at = CURRENT_TIMESTAMP
                WHERE approval_id = ?
                  AND status = 'executing'
                """,
                (
                    encoded_result,
                    approval_id,
                ),
            )

            if cursor.rowcount != 1:
                raise ValueError(
                    "approval is not in executing state: "
                    f"{approval_id}"
                )

        approval = (
            self.get(
                approval_id
            )
        )

        if approval is None:
            raise RuntimeError(
                "approval disappeared after unresolved "
                "execution result was recorded"
            )

        return approval

    # ============================================================
    # Terminal states
    # ============================================================

    def mark_approved(
        self,
        approval_id: str,
        result: dict[str, Any],
    ) -> ApprovalEntry:
        return self._finish_execution(
            approval_id=approval_id,
            status="approved",
            result=result,
        )

    def mark_failed(
        self,
        approval_id: str,
        result: dict[str, Any],
    ) -> ApprovalEntry:
        return self._finish_execution(
            approval_id=approval_id,
            status="failed",
            result=result,
        )

    def _finish_execution(
        self,
        approval_id: str,
        status: str,
        result: dict[str, Any],
    ) -> ApprovalEntry:
        if status not in {
            "approved",
            "failed",
        }:
            raise ValueError(
                "terminal approval status must be "
                "'approved' or 'failed'"
            )

        if not isinstance(
            result,
            dict,
        ):
            raise ValueError(
                "result must be a dict"
            )

        encoded_result = (
            self._encode_object(
                result
            )
        )

        with self._connect() as connection:
            cursor = connection.execute(
                """
                UPDATE approvals
                SET
                    status = ?,
                    result = ?,
                    updated_at = CURRENT_TIMESTAMP
                WHERE approval_id = ?
                  AND status = 'executing'
                """,
                (
                    status,
                    encoded_result,
                    approval_id,
                ),
            )

            if cursor.rowcount != 1:
                raise ValueError(
                    "approval is not in executing state: "
                    f"{approval_id}"
                )

        approval = self.get(
            approval_id
        )

        if approval is None:
            raise RuntimeError(
                "approval disappeared after update"
            )

        return approval

    # ============================================================
    # Inspection
    # ============================================================

    def changes_since(self, *, owner: str | None, seconds: int) -> int:
        """How many changes this account ran (or started) in the last ``seconds``, for the change guard.

        A change counts once it is claimed for execution: executing, approved or failed. Pending and
        rejected approvals never ran anything. Timestamps are SQLite's UTC ``CURRENT_TIMESTAMP``.
        """
        if type(seconds) is not int or seconds <= 0:
            raise ValueError("seconds must be a positive integer")
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT COUNT(*) AS count
                FROM approvals
                WHERE owner IS ?
                  AND status IN ('executing', 'approved', 'failed')
                  AND updated_at >= datetime('now', ?)
                """,
                (owner, f"-{seconds} seconds"),
            ).fetchone()
        return int(row["count"])

    def count(self) -> int:
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT COUNT(*) AS count
                FROM approvals
                """
            ).fetchone()

        return int(
            row["count"]
        )

    # ============================================================
    # SQLite
    # ============================================================

    def _connect(
        self,
    ) -> sqlite3.Connection:
        connection = sqlite3.connect(
            self.path,
            timeout=5.0,
        )

        connection.row_factory = (
            sqlite3.Row
        )

        connection.execute(
            "PRAGMA busy_timeout = 5000"
        )

        connection.execute(
            "PRAGMA journal_mode = WAL"
        )

        connection.execute(
            "PRAGMA synchronous = FULL"
        )

        return connection

    # ============================================================
    # Serialization
    # ============================================================

    @staticmethod
    def _encode_object(
        value: dict[str, Any],
    ) -> str:
        return json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )

    @staticmethod
    def _decode_object(
        value: str,
    ) -> dict[str, Any]:
        decoded = json.loads(
            value
        )

        if not isinstance(
            decoded,
            dict,
        ):
            raise ValueError(
                "stored JSON must decode "
                "to an object"
            )

        return decoded

    def _row_to_entry(
        self,
        row: sqlite3.Row,
    ) -> ApprovalEntry:
        status = row[
            "status"
        ]

        if (
            status
            not in VALID_APPROVAL_STATUSES
        ):
            raise ValueError(
                "invalid stored approval status: "
                f"{status}"
            )

        result_json = row[
            "result"
        ]

        result = (
            None
            if result_json is None
            else self._decode_object(
                result_json
            )
        )

        return ApprovalEntry(
            approval_id=row[
                "approval_id"
            ],
            tool=row[
                "tool"
            ],
            arguments=self._decode_object(
                row["arguments"]
            ),
            risk=row[
                "risk"
            ],
            status=status,
            result=result,
            created_at=row[
                "created_at"
            ],
            updated_at=row[
                "updated_at"
            ],
            owner=row["owner"],
            submission_id=row["submission_id"],
        )
