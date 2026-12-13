"""FastAPI application. Routes are thin: the pipeline and database do the work.

The LLM, embedder and database arrive as dependencies so tests can replace
them. Routes are plain `def`, so FastAPI runs them in a thread pool and a slow
model call does not block other requests.
"""

import hashlib
import logging
from functools import lru_cache

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile

from screener import __version__
from screener.config import Settings, get_settings
from screener.db import Database
from screener.extraction import extract_requirements
from screener.llm import LLMClient, build_llm
from screener.parsing import EmptyResumeError, parse_pdf
from screener.pipeline import screen
from screener.retrieval import Embedder, get_embedder
from screener.schemas import (
    EvidenceItem,
    EvidenceResponse,
    HealthResponse,
    JobCreate,
    JobResponse,
    RankedCandidate,
    RankingResponse,
    RequirementsUpdate,
    UploadResponse,
    UploadResult,
)

MAX_PDF_BYTES = 5 * 1024 * 1024
log = logging.getLogger(__name__)

app = FastAPI(title="Resume Screener", version=__version__)


@lru_cache
def _database(path: str) -> Database:
    return Database(path)


def get_db(settings: Settings = Depends(get_settings)) -> Database:
    return _database(settings.database_path)


def get_llm(settings: Settings = Depends(get_settings)) -> LLMClient:
    try:
        return build_llm(settings)
    except RuntimeError as exc:
        raise HTTPException(503, str(exc)) from exc


def get_line_embedder(settings: Settings = Depends(get_settings)) -> Embedder:
    return get_embedder(settings.embedding_model)


def _require_job(db: Database, job_id: int) -> None:
    if not db.job_exists(job_id):
        raise HTTPException(404, f"job {job_id} not found")


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    settings = get_settings()
    return HealthResponse(
        status="ok",
        version=__version__,
        llm_model=settings.gemini_model,
        # Report only whether a key exists, never the key itself.
        llm_key_configured=bool(settings.gemini_api_key),
    )


@app.post("/jobs", response_model=JobResponse, status_code=201)
def create_job(body: JobCreate, db: Database = Depends(get_db), llm: LLMClient = Depends(get_llm)) -> JobResponse:
    try:
        requirements = extract_requirements(body.description, llm)
    except Exception as exc:  # provider errors and invalid model output alike
        log.exception("requirement extraction failed")
        raise HTTPException(502, f"requirement extraction failed: {type(exc).__name__}") from exc
    return JobResponse(job_id=db.create_job(body.description, requirements), requirements=requirements)


@app.put("/jobs/{job_id}/requirements", response_model=JobResponse)
def update_requirements(job_id: int, body: RequirementsUpdate, db: Database = Depends(get_db)) -> JobResponse:
    _require_job(db, job_id)
    # Scores are only comparable if every candidate was judged on the same list.
    if db.has_candidates(job_id):
        raise HTTPException(409, "resumes are already scored against these requirements; create a new job")
    db.replace_requirements(job_id, body.requirements)
    return JobResponse(job_id=job_id, requirements=body.requirements)


@app.post("/jobs/{job_id}/resumes", response_model=UploadResponse)
def upload_resumes(
    job_id: int,
    files: list[UploadFile] = File(...),
    db: Database = Depends(get_db),
    llm: LLMClient = Depends(get_llm),
    embedder: Embedder = Depends(get_line_embedder),
    settings: Settings = Depends(get_settings),
) -> UploadResponse:
    """Score each file on its own: one bad file does not fail the batch."""
    _require_job(db, job_id)
    requirements = db.get_requirements(job_id)
    results = []
    for upload in files:
        name = upload.filename or "resume.pdf"
        data = upload.file.read(MAX_PDF_BYTES + 1)
        if len(data) > MAX_PDF_BYTES:
            results.append(UploadResult(filename=name, error="file is larger than 5 MB"))
            continue
        file_hash = hashlib.sha256(data).hexdigest()
        if existing := db.find_candidate(job_id, file_hash):
            results.append(
                UploadResult(filename=name, candidate_id=existing["id"], score=existing["score"], duplicate=True)
            )
            continue
        try:
            screening = screen(parse_pdf(data), requirements, llm, embedder, settings)
        except EmptyResumeError as exc:
            results.append(UploadResult(filename=name, error=str(exc)))
            continue
        except Exception as exc:  # e.g. daily quota used up; keep what already worked
            log.exception("screening failed for one upload")
            results.append(UploadResult(filename=name, error=f"screening failed: {type(exc).__name__}"))
            continue
        candidate_id = db.save_candidate(job_id, name, file_hash, screening)
        results.append(UploadResult(filename=name, candidate_id=candidate_id, score=screening.score))
    return UploadResponse(results=results)


@app.get("/jobs/{job_id}/ranking", response_model=RankingResponse)
def ranking(job_id: int, db: Database = Depends(get_db)) -> RankingResponse:
    _require_job(db, job_id)
    candidates: list[RankedCandidate] = []
    for position, row in enumerate(db.ranked_candidates(job_id), start=1):
        tied = candidates and candidates[-1].score == row["score"]
        candidates.append(
            RankedCandidate(
                rank=candidates[-1].rank if tied else position,
                candidate_id=row["id"],
                filename=row["filename"],
                score=row["score"],
                flagged=row["flagged"],
            )
        )
    return RankingResponse(job_id=job_id, candidates=candidates)


@app.get("/candidates/{candidate_id}/evidence", response_model=EvidenceResponse)
def evidence(candidate_id: int, db: Database = Depends(get_db)) -> EvidenceResponse:
    row = db.get_candidate(candidate_id)
    if row is None:
        raise HTTPException(404, f"candidate {candidate_id} not found")
    judgements = {j.requirement_id: j for j in db.get_judgements(candidate_id)}
    return EvidenceResponse(
        candidate_id=candidate_id,
        filename=row["filename"],
        score=row["score"],
        evidence=[
            EvidenceItem(requirement=r, judgement=judgements[r.id]) for r in db.get_requirements(row["job_id"])
        ],
        lines=db.get_lines(candidate_id),
    )
