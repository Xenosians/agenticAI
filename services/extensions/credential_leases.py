"""Encrypted provider credentials scoped to one Phoenix durable submission."""
from __future__ import annotations

import json
import re
import time

from services.extensions.links import KINDS, SECRET_FIELD, LinkError, _validated

SUBMISSION_ID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}")
LEASE_SECONDS = 60 * 60


class CredentialLeaseError(ValueError):
    """A one-request credential lease was refused without echoing secret input."""


class CredentialLeases:
    """Encrypted one-request credentials; never included in list or job output."""

    def __init__(self, store):
        self.store = store
        with store.connect() as db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS credential_lease (
                    owner TEXT NOT NULL,
                    submission_id TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    data TEXT NOT NULL,
                    secret BLOB NOT NULL,
                    job_id TEXT,
                    expires_at REAL NOT NULL,
                    PRIMARY KEY(owner, submission_id)
                )
            """)

    def save(self, owner: str, submission_id: str, provider: str, credential: dict) -> dict:
        if not isinstance(owner, str) or not owner or len(owner) > 200:
            raise CredentialLeaseError("The account is not valid.")
        if not isinstance(submission_id, str) or not SUBMISSION_ID.fullmatch(submission_id):
            raise CredentialLeaseError("The saved request identity is not valid.")
        if provider not in KINDS:
            raise CredentialLeaseError("This provider does not have a one-request credential form yet.")
        try:
            data, secret = _validated(provider, credential, None)
        except LinkError as exc:
            raise CredentialLeaseError(exc.message) from None
        expires_at = time.time() + LEASE_SECONDS
        encrypted = self.store.cipher.encrypt(secret.encode())
        with self.store.connect() as db:
            db.execute("DELETE FROM credential_lease WHERE expires_at <= ?", (time.time(),))
            db.execute("""
                INSERT INTO credential_lease(owner, submission_id, provider, data, secret, job_id, expires_at)
                VALUES (?, ?, ?, ?, ?, NULL, ?)
                ON CONFLICT(owner, submission_id) DO UPDATE SET
                    provider=excluded.provider, data=excluded.data, secret=excluded.secret,
                    job_id=NULL, expires_at=excluded.expires_at
            """, (owner, submission_id, provider, json.dumps(data, sort_keys=True), encrypted, expires_at))
        return {"provider": provider, "saved": False, "expires_in_seconds": LEASE_SECONDS}

    def get_for_submission(self, owner: str, submission_id: str, provider: str) -> dict | None:
        if not owner or not submission_id or provider not in KINDS:
            return None
        with self.store.connect() as db:
            row = db.execute("SELECT provider, data, secret, expires_at FROM credential_lease "
                             "WHERE owner=? AND submission_id=?", (owner, submission_id)).fetchone()
            if row is None:
                return None
            if row["expires_at"] <= time.time():
                db.execute("DELETE FROM credential_lease WHERE owner=? AND submission_id=?",
                           (owner, submission_id))
                return None
            if row["provider"] != provider:
                return None
            field = SECRET_FIELD[provider]
            secret = self.store.cipher.decrypt(row["secret"]).decode()
            return {**json.loads(row["data"]), field: secret}

    def remove_for_submission(self, owner: str, submission_id: str) -> bool:
        with self.store.connect() as db:
            return db.execute("DELETE FROM credential_lease WHERE owner=? AND submission_id=?",
                              (owner, submission_id)).rowcount == 1
