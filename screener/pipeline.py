"""The straight line from resume lines to a scored evidence table.

The two switches exist for the evaluation: redaction on or off (bias comparison)
and retrieval on or off (retrieval check).
"""

from dataclasses import dataclass

from screener.config import Settings
from screener.judging import judge
from screener.llm import LLMClient
from screener.redaction import redact_lines
from screener.retrieval import Embedder, LineIndex
from screener.schemas import Requirement, ResumeLine, VerifiedJudgement
from screener.scoring import score


@dataclass
class ScreeningResult:
    lines: list[ResumeLine]  # exactly the text the model was shown (redacted or not)
    judgements: list[VerifiedJudgement]
    score: float


def screen(
    lines: list[ResumeLine],
    requirements: list[Requirement],
    llm: LLMClient,
    embedder: Embedder,
    settings: Settings,
    use_redaction: bool = True,
    use_retrieval: bool | None = None,
) -> ScreeningResult:
    if use_retrieval is None:
        use_retrieval = settings.use_retrieval
    if use_redaction:
        lines = redact_lines(lines).lines
    index = LineIndex(lines, embedder) if use_retrieval else None
    judgements = [
        judge(req, index.top_k(req.text, settings.retrieve_top_k) if index else lines, llm) for req in requirements
    ]
    total = score(requirements, judgements, settings.weight_must, settings.weight_nice)
    return ScreeningResult(lines=lines, judgements=judgements, score=total)
