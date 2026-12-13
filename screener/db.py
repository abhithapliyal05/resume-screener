"""SQLite storage, using the standard library so every query is visible.

Only the redacted text of a resume is stored; the uploaded PDF and the original
text are thrown away. The file name is kept so the recruiter can tell
candidates apart, and it is never sent to the model.
"""

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager

from screener.pipeline import ScreeningResult
from screener.schemas import Requirement, ResumeLine, VerifiedJudgement

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    description TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS requirements (
    job_id INTEGER NOT NULL REFERENCES jobs(id),
    req_id TEXT NOT NULL,
    position INTEGER NOT NULL,
    text TEXT NOT NULL,
    type TEXT NOT NULL,
    PRIMARY KEY (job_id, req_id)
);
CREATE TABLE IF NOT EXISTS candidates (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id INTEGER NOT NULL REFERENCES jobs(id),
    filename TEXT NOT NULL,
    file_hash TEXT NOT NULL,
    score REAL NOT NULL,
    UNIQUE (job_id, file_hash)
);
CREATE TABLE IF NOT EXISTS lines (
    candidate_id INTEGER NOT NULL REFERENCES candidates(id),
    line_id INTEGER NOT NULL,
    text TEXT NOT NULL,
    PRIMARY KEY (candidate_id, line_id)
);
CREATE TABLE IF NOT EXISTS judgements (
    candidate_id INTEGER NOT NULL REFERENCES candidates(id),
    req_id TEXT NOT NULL,
    verdict TEXT NOT NULL,
    line_ids TEXT NOT NULL,
    quote TEXT NOT NULL,
    verified INTEGER NOT NULL,
    flagged INTEGER NOT NULL,
    PRIMARY KEY (candidate_id, req_id)
);
"""


class Database:
    def __init__(self, path: str):
        self.path = path
        with self._connect() as db:
            db.executescript(SCHEMA)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """One connection per operation: commits on success, rolls back on error."""
        db = sqlite3.connect(self.path)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        try:
            with db:
                yield db
        finally:
            db.close()

    # --- Jobs and requirements ----------------------------------------------

    def create_job(self, description: str, requirements: list[Requirement]) -> int:
        with self._connect() as db:
            job_id = db.execute("INSERT INTO jobs (description) VALUES (?)", (description,)).lastrowid
            self._insert_requirements(db, job_id, requirements)
        return job_id

    def job_exists(self, job_id: int) -> bool:
        with self._connect() as db:
            return db.execute("SELECT 1 FROM jobs WHERE id = ?", (job_id,)).fetchone() is not None

    def replace_requirements(self, job_id: int, requirements: list[Requirement]) -> None:
        with self._connect() as db:
            db.execute("DELETE FROM requirements WHERE job_id = ?", (job_id,))
            self._insert_requirements(db, job_id, requirements)

    def get_requirements(self, job_id: int) -> list[Requirement]:
        with self._connect() as db:
            rows = db.execute("SELECT * FROM requirements WHERE job_id = ? ORDER BY position", (job_id,)).fetchall()
        return [Requirement(id=r["req_id"], text=r["text"], type=r["type"]) for r in rows]

    @staticmethod
    def _insert_requirements(db: sqlite3.Connection, job_id: int, requirements: list[Requirement]) -> None:
        db.executemany(
            "INSERT INTO requirements VALUES (?, ?, ?, ?, ?)",
            [(job_id, r.id, pos, r.text, r.type.value) for pos, r in enumerate(requirements)],
        )

    # --- Candidates -----------------------------------------------------------

    def has_candidates(self, job_id: int) -> bool:
        with self._connect() as db:
            return db.execute("SELECT 1 FROM candidates WHERE job_id = ?", (job_id,)).fetchone() is not None

    def find_candidate(self, job_id: int, file_hash: str) -> sqlite3.Row | None:
        with self._connect() as db:
            return db.execute(
                "SELECT id, score FROM candidates WHERE job_id = ? AND file_hash = ?", (job_id, file_hash)
            ).fetchone()

    def save_candidate(self, job_id: int, filename: str, file_hash: str, result: ScreeningResult) -> int:
        """Store a fully screened resume in one transaction, so none is half saved."""
        with self._connect() as db:
            candidate_id = db.execute(
                "INSERT INTO candidates (job_id, filename, file_hash, score) VALUES (?, ?, ?, ?)",
                (job_id, filename, file_hash, result.score),
            ).lastrowid
            db.executemany(
                "INSERT INTO lines VALUES (?, ?, ?)", [(candidate_id, ln.id, ln.text) for ln in result.lines]
            )
            db.executemany(
                "INSERT INTO judgements VALUES (?, ?, ?, ?, ?, ?, ?)",
                [
                    (candidate_id, j.requirement_id, j.verdict.value, json.dumps(j.line_ids), j.quote,
                     j.verified, j.flagged)
                    for j in result.judgements
                ],
            )
        return candidate_id

    def get_candidate(self, candidate_id: int) -> sqlite3.Row | None:
        with self._connect() as db:
            return db.execute("SELECT * FROM candidates WHERE id = ?", (candidate_id,)).fetchone()

    def ranked_candidates(self, job_id: int) -> list[sqlite3.Row]:
        with self._connect() as db:
            return db.execute(
                """SELECT c.id, c.filename, c.score,
                          (SELECT COUNT(*) FROM judgements j WHERE j.candidate_id = c.id AND j.flagged) AS flagged
                   FROM candidates c WHERE c.job_id = ? ORDER BY c.score DESC, c.id""",
                (job_id,),
            ).fetchall()

    def get_lines(self, candidate_id: int) -> list[ResumeLine]:
        with self._connect() as db:
            rows = db.execute("SELECT * FROM lines WHERE candidate_id = ? ORDER BY line_id", (candidate_id,)).fetchall()
        return [ResumeLine(id=r["line_id"], text=r["text"]) for r in rows]

    def get_judgements(self, candidate_id: int) -> list[VerifiedJudgement]:
        with self._connect() as db:
            rows = db.execute("SELECT * FROM judgements WHERE candidate_id = ?", (candidate_id,)).fetchall()
        return [
            VerifiedJudgement(
                requirement_id=r["req_id"],
                verdict=r["verdict"],
                line_ids=json.loads(r["line_ids"]),
                quote=r["quote"],
                verified=bool(r["verified"]),
                flagged=bool(r["flagged"]),
            )
            for r in rows
        ]
