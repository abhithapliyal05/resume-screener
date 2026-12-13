"""Checks on the synthetic evaluation set. No model calls."""

from dataclasses import replace

import pytest

from eval.resumes import BIAS_BASE_IDS, RESUMES, VARIANTS, render
from screener.parsing import lines_from_text
from screener.redaction import redact_lines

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
