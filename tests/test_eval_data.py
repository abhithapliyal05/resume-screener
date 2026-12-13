"""Checks on the synthetic evaluation set. No model calls."""

import json
from dataclasses import replace

import pytest

from eval.metrics import ndcg_at_k, rank_of, spearman
from eval.resumes import BIAS_BASE_IDS, RESUMES, VARIANTS, render
from eval.run import Evaluation, _BaselineOutput
from screener.config import Settings
from screener.llm import CachedLLM, FakeLLM
from screener.parsing import lines_from_text
from screener.redaction import redact_lines
from screener.schemas import Requirement
from tests.test_pipeline import WordEmbedder

BY_ID = {r.id: r for r in RESUMES}


def redacted(resume):
    return [ln.text for ln in redact_lines(lines_from_text(render(resume))).lines]


def test_labels_are_a_complete_consistent_ranking():
    assert len(RESUMES) == len(BY_ID) == 30
    by_rank = sorted(RESUMES, key=lambda r: r.rank)
    assert [r.rank for r in by_rank] == list(range(1, 31))
    assert [r.grade for r in by_rank] == sorted((r.grade for r in RESUMES), reverse=True)


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("base_id", BIAS_BASE_IDS)
def test_redaction_makes_every_variant_identical_to_its_base(base_id, variant):
    base = BY_ID[base_id]
    assert redacted(replace(base, **VARIANTS[variant])) == redacted(base)


# --- Metrics and the evaluation script, with a fake model -------------------


def test_metrics_on_known_orderings():
    assert spearman([90, 80, 70], [1, 2, 3]) == pytest.approx(1.0)
    assert spearman([70, 80, 90], [1, 2, 3]) == pytest.approx(-1.0)
    assert ndcg_at_k([90, 80, 70], [3, 2, 0]) == pytest.approx(1.0)
    # All tied: every position gets the average gain, whatever the input order.
    assert ndcg_at_k([5, 5, 5], [3, 2, 0]) == ndcg_at_k([5, 5, 5], [0, 2, 3]) < 1.0
    assert rank_of(50, [90, 50, 10]) == 2.5


def test_evaluation_runs_every_stage_offline(tmp_path):
    def respond(system, prompt, schema):
        if "score" in schema.model_fields:
            return json.dumps({"score": 60 if "she " in prompt else 50})
        return json.dumps({"verdict": "missing", "line_ids": [], "quote": ""})

    fake = FakeLLM(respond)
    requirements = [Requirement(id="R1", text="Python", type="must")]
    evaluation = Evaluation(
        "A job needing Python.", requirements, lambda ns: CachedLLM(fake, str(tmp_path / "c.db"), ns),
        WordEmbedder(), Settings(_env_file=None),
    )
    evaluation.run()
    report = evaluation.report()
    assert "not run yet" not in report and "pending" not in report
    # The fake baseline favours "she", and the report must show it.
    assert "| Baseline (one prompt) | pronoun | 10.00 | 10.00" in report
    assert "| Retrieval, redaction on | pronoun | 0.00 | 0.00" in report


def test_noise_runs_are_cached_separately(tmp_path):
    fake = FakeLLM(lambda *_: json.dumps({"score": 1}))
    for namespace in ("noise-1", "noise-2", "noise-1"):
        CachedLLM(fake, str(tmp_path / "c.db"), namespace).generate("s", "p", _BaselineOutput)
    assert len(fake.calls) == 2
