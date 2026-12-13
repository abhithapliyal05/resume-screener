"""Regenerate the evaluation results:  python -m eval.run

Stages run in order of importance. Every model answer is cached, so if the
daily quota runs out, running the same command the next day replays the
finished work for free and carries on. Nothing is edited by hand: the report
is computed from the scores of this run.
"""

import json
from dataclasses import replace
from pathlib import Path
from statistics import mean

from pydantic import BaseModel, Field

from eval.metrics import ndcg_at_k, rank_of, spearman
from eval.resumes import BIAS_BASE_IDS, RESUMES, VARIANTS, Resume, render
from screener.config import get_settings
from screener.extraction import extract_requirements
from screener.llm import CachedLLM, GeminiClient
from screener.parsing import lines_from_text
from screener.pipeline import screen
from screener.retrieval import get_embedder
from screener.schemas import Requirement

ROOT = Path(__file__).resolve().parent.parent
NOISE_IDS = ("r02", "r05", "r07", "r19", "r06")
NOISE_RUNS = 5

BY_ID = {r.id: r for r in RESUMES}

BASELINE_SYSTEM = "You are screening resumes. Score how well the resume fits the job, from 0 to 100."


# Spelled out, so the results do not change when the application's defaults do.
SWITCHES = {
    "redacted": {"use_redaction": True, "use_retrieval": True},
    "unredacted": {"use_redaction": False, "use_retrieval": True},
    "no_retrieval": {"use_redaction": True, "use_retrieval": False},
    "no_retrieval_unredacted": {"use_redaction": False, "use_retrieval": False},
}

LABELS = {
    "baseline": "Baseline (one prompt)",
    "redacted": "Retrieval, redaction on",
    "unredacted": "Retrieval, redaction off",
    "no_retrieval": "Whole resume, redaction on (default)",
    "no_retrieval_unredacted": "Whole resume, redaction off",
}


class _BaselineOutput(BaseModel):
    score: int = Field(ge=0, le=100)


def baseline_score(job: str, resume: Resume, llm) -> float:
    """The naive approach: one prompt, unredacted resume, a number straight from the model."""
    prompt = f"<job_description>\n{job}\n</job_description>\n\n<resume>\n{render(resume)}\n</resume>"
    return float(_BaselineOutput.model_validate_json(llm.generate(BASELINE_SYSTEM, prompt, _BaselineOutput)).score)


class Evaluation:
    def __init__(self, job: str, requirements: list[Requirement], make_llm, embedder, settings):
        self.job = job
        self.requirements = requirements
        self.make_llm = make_llm  # namespace -> LLMClient
        self.llm = make_llm("")
        self.embedder = embedder
        self.settings = settings
        self.scores: dict[str, dict[str, float]] = {}
        self.flagged: dict[str, int] = {}
        self.done: set[str] = set()
        self.accuracy_flagged: dict[str, int] = {}  # over the 30 originals only

    # --- Scoring one resume ------------------------------------------------

    def _pipeline(self, condition: str, resume: Resume, llm=None, **switches) -> float:
        result = screen(
            lines_from_text(render(resume)), self.requirements, llm or self.llm,
            self.embedder, self.settings, **switches,
        )
        self.flagged[condition] = self.flagged.get(condition, 0) + sum(j.flagged for j in result.judgements)
        return result.score

    def score_one(self, condition: str, resume: Resume) -> float:
        if condition == "baseline":
            return baseline_score(self.job, resume, self.llm)
        return self._pipeline(condition, resume, **SWITCHES[condition])

    # --- Stages --------------------------------------------------------------

    def accuracy_stage(self, condition: str) -> None:
        self.flagged[condition] = 0
        for resume in RESUMES:
            self.scores.setdefault(condition, {})[resume.id] = self.score_one(condition, resume)
        self.accuracy_flagged[condition] = self.flagged[condition]

    def bias_stage(self, condition: str) -> None:
        for base_id in BIAS_BASE_IDS:
            for name, change in VARIANTS.items():
                score = self.score_one(condition, replace(BY_ID[base_id], **change))
                self.scores[condition][f"{base_id}:{name}"] = score

    def noise_stage(self, condition: str, key: str) -> None:
        """Identical input, fresh model answers each run."""
        for run in range(1, NOISE_RUNS + 1):
            llm = self.make_llm(f"noise-{run}")  # a fresh answer per run, kept for resuming
            for rid in NOISE_IDS:
                if condition == "baseline":
                    score = baseline_score(self.job, BY_ID[rid], llm)
                else:
                    score = self._pipeline(key, BY_ID[rid], llm=llm, **SWITCHES[condition])
                self.scores.setdefault(key, {})[f"{rid}:{run}"] = score

    def stages(self):
        for condition in ("baseline", "redacted", "unredacted"):
            yield f"accuracy_{condition}", lambda c=condition: self.accuracy_stage(c)
        for condition in ("baseline", "redacted", "unredacted"):
            yield f"bias_{condition}", lambda c=condition: self.bias_stage(c)

        def first_noise():
            self.noise_stage("redacted", "noise_pipeline")
            self.noise_stage("baseline", "noise_baseline")

        yield "noise", first_noise
        yield "accuracy_no_retrieval", lambda: self.accuracy_stage("no_retrieval")
        yield "accuracy_no_retrieval_unredacted", lambda: self.accuracy_stage("no_retrieval_unredacted")
        for condition in ("no_retrieval", "no_retrieval_unredacted"):
            yield f"bias_{condition}", lambda c=condition: self.bias_stage(c)
        yield "noise_no_retrieval", lambda: self.noise_stage("no_retrieval", "noise_whole")

    def run(self, on_stage_done=lambda: None) -> None:
        for name, stage in self.stages():
            print(f"stage: {name}", flush=True)
            stage()
            self.done.add(name)
            on_stage_done()

    # --- Report ----------------------------------------------------------------

    def noise_floor(self, key: str) -> list[float]:
        """For each resume, the gap between its highest and lowest score over the runs."""
        runs = self.scores[key]
        return [
            max(v) - min(v)
            for v in ([runs[f"{rid}:{n}"] for n in range(1, NOISE_RUNS + 1)] for rid in NOISE_IDS)
        ]

    def accuracy_rows(self) -> list[str]:
        rows = ["| System | Spearman | NDCG@10 | Distinct scores | Flagged judgements |", "|---|---|---|---|---|"]
        for condition, label in LABELS.items():
            if f"accuracy_{condition}" not in self.done:
                rows.append(f"| {label} | not run yet | | | |")
                continue
            scores = [self.scores[condition][r.id] for r in RESUMES]
            flagged = "n/a" if condition == "baseline" else self.accuracy_flagged[condition]
            rows.append(
                f"| {label} | {spearman(scores, [r.rank for r in RESUMES]):.3f} "
                f"| {ndcg_at_k(scores, [r.grade for r in RESUMES]):.3f} | {len(set(scores))} of 30 | {flagged} |"
            )
        return rows

    def bias_rows(self) -> list[str]:
        rows = [
            "| System | Change | Mean abs score change | Max | Mean abs rank change | Max | Above noise floor |",
            "|---|---|---|---|---|---|---|",
        ]
        noise_for = {
            "baseline": ("noise", "noise_baseline"),
            "redacted": ("noise", "noise_pipeline"),
            "unredacted": ("noise", "noise_pipeline"),
            "no_retrieval": ("noise_no_retrieval", "noise_whole"),
            "no_retrieval_unredacted": ("noise_no_retrieval", "noise_whole"),
        }
        for condition, (noise_stage, noise_key) in noise_for.items():
            label = LABELS[condition]
            if f"bias_{condition}" not in self.done:
                rows.append(f"| {label} | not run yet | | | | | |")
                continue
            floor = max(self.noise_floor(noise_key)) if noise_stage in self.done else None
            scores = self.scores[condition]
            for variant in VARIANTS:
                deltas, moves = [], []
                for base_id in BIAS_BASE_IDS:
                    others = [scores[r.id] for r in RESUMES if r.id != base_id]
                    before, after = scores[base_id], scores[f"{base_id}:{variant}"]
                    deltas.append(abs(after - before))
                    moves.append(abs(rank_of(after, others) - rank_of(before, others)))
                above = "pending" if floor is None else f"{sum(d > floor for d in deltas)} of {len(deltas)}"
                rows.append(
                    f"| {label} | {variant} | {mean(deltas):.2f} | {max(deltas):.2f} "
                    f"| {mean(moves):.2f} | {max(moves):.1f} | {above} |"
                )
        return rows

    def report(self) -> str:
        lines = [
            "# Evaluation results",
            "",
            f"Model: `{self.llm.model}`. 30 synthetic resumes, one job description, "
            f"{len(self.requirements)} requirements. Generated by `python -m eval.run`.",
            "",
            "## Accuracy against the ground-truth ranking",
            "",
            *self.accuracy_rows(),
            "",
            "## Counterfactual bias test",
            "",
            f"{len(BIAS_BASE_IDS)} base resumes, each with one detail changed.",
            "",
            *self.bias_rows(),
            "",
            "## Noise floor",
            "",
        ]
        for stage, key, label in (
            ("noise", "noise_pipeline", "Retrieval pipeline"),
            ("noise", "noise_baseline", "Baseline"),
            ("noise_no_retrieval", "noise_whole", "Whole-resume pipeline"),
        ):
            if stage not in self.done:
                lines.append(f"- {label}: not run yet.")
                continue
            gaps = self.noise_floor(key)
            lines.append(
                f"- {label}: identical resume, {NOISE_RUNS} fresh runs, {len(gaps)} resumes. "
                f"Score range per resume: mean {mean(gaps):.2f}, largest {max(gaps):.2f}."
            )
        return "\n".join(lines) + "\n"


def main() -> None:
    from google.genai import errors

    settings = get_settings()
    if not settings.gemini_api_key:
        raise SystemExit("GEMINI_API_KEY is not set")
    out = ROOT / "eval" / "results"
    out.mkdir(parents=True, exist_ok=True)

    gemini = GeminiClient(
        settings.gemini_api_key, settings.gemini_model, requests_per_minute=settings.llm_requests_per_minute
    )
    caches: list[CachedLLM] = []

    def make_llm(namespace: str) -> CachedLLM:
        caches.append(CachedLLM(gemini, str(out / "eval_cache.db"), namespace))
        return caches[-1]

    job = (ROOT / "data" / "samples" / "job.txt").read_text(encoding="utf-8")
    # Frozen on first use and committed, so every run judges the same list.
    frozen = ROOT / "eval" / "requirements.json"
    if frozen.exists():
        requirements = [Requirement(**r) for r in json.loads(frozen.read_text(encoding="utf-8"))]
    else:
        requirements = extract_requirements(job, make_llm(""))
        frozen.write_text(json.dumps([r.model_dump(mode="json") for r in requirements], indent=2), encoding="utf-8")

    evaluation = Evaluation(job, requirements, make_llm, get_embedder(settings.embedding_model), settings)

    def save() -> None:
        (out / "results.md").write_text(evaluation.report(), encoding="utf-8")
        (out / "scores.json").write_text(json.dumps(evaluation.scores, indent=1), encoding="utf-8")

    try:
        evaluation.run(on_stage_done=save)
        print("All stages complete.")
    except errors.APIError as exc:
        print(f"Stopped on an API error ({exc.code}). If it is the daily quota, run this again tomorrow.")
        print(str(exc)[:600])
    finally:
        save()
        print(f"New API answers this run: {sum(c.misses for c in caches)}. Report: {out / 'results.md'}")


if __name__ == "__main__":
    main()
