import pytest

from screener.parsing import EmptyResumeError, lines_from_text, parse_pdf
from tests.conftest import SAMPLE_RESUME


def test_pdf_becomes_numbered_lines(sample_pdf):
    lines = parse_pdf(sample_pdf)
    assert lines[0].id == 1
    assert lines[0].text == "Priya Ramanathan"
    assert [ln.id for ln in lines] == list(range(1, len(lines) + 1))
    assert any("FastAPI" in ln.text for ln in lines)


def test_pdf_line_count_matches_source(sample_pdf):
    assert len(parse_pdf(sample_pdf)) == len(lines_from_text(SAMPLE_RESUME))


def test_blank_pdf_is_rejected(blank_pdf):
    with pytest.raises(EmptyResumeError):
        parse_pdf(blank_pdf)


def test_non_pdf_is_rejected():
    with pytest.raises(EmptyResumeError):
        parse_pdf(b"this is not a pdf")


def test_whitespace_is_normalised_and_empty_lines_dropped():
    lines = lines_from_text("  a   b \n\n\t\nc")
    assert [(ln.id, ln.text) for ln in lines] == [(1, "a b"), (2, "c")]
