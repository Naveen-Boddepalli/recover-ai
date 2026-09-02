"""Durable scheduler with leased jobs on virtual time (plan.md §11, §19 Phase 4).

Jobs live in the database, not in a Python heap, so a 14-day recovery campaign
is a real durable workflow that happens to replay in seconds — the same code
path runs against a wall clock, with only the executor swapped.

Leasing rather than deleting means a worker that dies mid-job does not lose it:
the lease expires and the job becomes claimable again. Combined with the
execution-side idempotency key, a redelivered job cannot charge twice.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass

LEASE_SECONDS = 300
MAX_ATTEMPTS = 5


@dataclass(frozen=True, slots=True)
class Job:
    job_id: str
    kind: str
    ref_id: str
    run_at: int
    attempts: int
    payload: dict

    @property
    def is_poisoned(self) -> bool:
        return self.attempts > MAX_ATTEMPTS


class Scheduler:
    def __init__(self, conn) -> None:
        self.conn = conn

    def enqueue(self, kind: str, ref_id: str, run_at: int, payload: dict | None = None) -> str:
        job_id = f"J-{uuid.uuid4().hex[:12]}"
        self.conn.execute(
            "INSERT INTO scheduler_jobs (job_id, kind, ref_id, run_at, payload) VALUES (?,?,?,?,?)",
            (job_id, kind, ref_id, int(run_at), json.dumps(payload or {})),
        )
        return job_id

    def next_due_time(self) -> int | None:
        row = self.conn.execute(
            "SELECT MIN(run_at) AS t FROM scheduler_jobs WHERE state='pending'"
        ).fetchone()
        return row["t"] if row and row["t"] is not None else None

    def claim_due(self, now: int, limit: int = 512) -> list[Job]:
        """Lease everything due at or before `now`.

        Two-step claim (SELECT then conditional UPDATE) so a concurrent worker
        cannot take the same job: the UPDATE only succeeds while the row is
        still unleased.
        """
        rows = self.conn.execute(
            "SELECT * FROM scheduler_jobs WHERE state='pending' AND run_at<=? "
            "ORDER BY run_at LIMIT ?",
            (int(now), int(limit)),
        ).fetchall()
        claimed: list[Job] = []
        for r in rows:
            # Poison pill. A job that has already burned MAX_ATTEMPTS leases is
            # failing repeatably, and re-leasing it forever is how a durable
            # queue turns into a hot loop that never drains. `Job.is_poisoned`
            # described this rule; nothing enforced it until here, so a job
            # whose handler raised every time would have been redelivered for
            # as long as the run lasted.
            if r["attempts"] >= MAX_ATTEMPTS:
                self.kill(r["job_id"])
                continue
            cur = self.conn.execute(
                "UPDATE scheduler_jobs SET state='leased', lease_until=?, attempts=attempts+1 "
                "WHERE job_id=? AND state='pending'",
                (int(now) + LEASE_SECONDS, r["job_id"]),
            )
            if cur.rowcount == 1:
                claimed.append(
                    Job(
                        job_id=r["job_id"],
                        kind=r["kind"],
                        ref_id=r["ref_id"],
                        run_at=r["run_at"],
                        attempts=r["attempts"] + 1,
                        payload=json.loads(r["payload"] or "{}"),
                    )
                )
        return claimed

    def complete(self, job_id: str) -> None:
        self.conn.execute("UPDATE scheduler_jobs SET state='done' WHERE job_id=?", (job_id,))

    def kill(self, job_id: str) -> None:
        self.conn.execute("UPDATE scheduler_jobs SET state='dead' WHERE job_id=?", (job_id,))

    def release_expired_leases(self, now: int) -> int:
        """A worker died holding a lease; make the job claimable again."""
        cur = self.conn.execute(
            "UPDATE scheduler_jobs SET state='pending' WHERE state='leased' AND lease_until < ?",
            (int(now),),
        )
        return cur.rowcount

    def cancel_for_ref(self, ref_id: str) -> int:
        """Chain resolved early — drop everything still queued against it."""
        cur = self.conn.execute(
            "UPDATE scheduler_jobs SET state='dead' WHERE ref_id=? AND state='pending'",
            (ref_id,),
        )
        return cur.rowcount

    def pending_count(self) -> int:
        return self.conn.execute(
            "SELECT COUNT(*) AS n FROM scheduler_jobs WHERE state='pending'"
        ).fetchone()["n"]
