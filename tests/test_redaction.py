import pytest

from screener.parsing import lines_from_text
from screener.redaction import redact_lines
from tests.conftest import SAMPLE_RESUME


@pytest.fixture(scope="module")
def redacted():
    result = redact_lines(lines_from_text(SAMPLE_RESUME))
    return result, "\n".join(ln.text for ln in result.lines)


@pytest.mark.parametrize(
    "identity",
    [
        "Priya", "Ramanathan",                      # name, incl. repeat in body
        "priya.r@example.com",                      # email
        "98765", "43210",                           # phone
        "linkedin", "github",                       # links
        "14/03/2003",                               # date of birth
        "Female", " she ", " her ", "Women",        # gendered words
        "Gandhi Road", "600042", "Chennai", "Tamil Nadu",  # address
        "Vellore", "Institute", "Delhi Public School",  # colleges
    ],
)
def test_identity_detail_is_removed(redacted, identity):
    _, text = redacted
    assert identity.lower() not in text.lower(), f"{identity!r} leaked into:\n{text}"


@pytest.mark.parametrize(
    "kept",
    ["B.Tech in Computer Science", "Infosys", "Python", "FastAPI", "ASP.NET", "Node.js", "30%", "2021 - 2025"],
)
def test_job_relevant_detail_is_kept(redacted, kept):
    _, text = redacted
    assert kept in text


def test_line_ids_are_unchanged(redacted):
    result, _ = redacted
    original = lines_from_text(SAMPLE_RESUME)
    assert [ln.id for ln in result.lines] == [ln.id for ln in original]


def test_placeholders_are_typed(redacted):
    _, text = redacted
    for tag in ["[NAME]", "[EMAIL]", "[PHONE]", "[LINK]", "[DOB]", "[ADDRESS]", "[COLLEGE]"]:
        assert tag in text


def test_pronouns_become_neutral(redacted):
    _, text = redacted
    assert "they reduced latency" in text
    assert "mentored their juniors" in text


def test_ms_degree_is_not_treated_as_title():
    lines = redact_lines(lines_from_text("Alex Kim\nMS in Data Science, 2024")).lines
    assert lines[1].text == "MS in Data Science, 2024"


def test_name_matching_is_case_sensitive():
    # A name token must not remove the same word used as an ordinary word.
    lines = redact_lines(lines_from_text("Will Grant\nI will grant access to repos")).lines
    assert lines[0].text == "[NAME] [NAME]"
    assert lines[1].text == "I will grant access to repos"


def test_year_ranges_are_not_phones():
    lines = redact_lines(lines_from_text("Sam Lee\nJan 2019 - Mar 2023, 2019 - 2023")).lines
    assert "[PHONE]" not in lines[1].text


SECOND_RESUME = """\
RESUME
Name: Rahul Verma
Austin, TX 78701 | rahul_verma@mail.co | (512) 555-0187
Mr. Verma holds an MS in Computer Science from the University of Texas at Austin.
He was chairman of the robotics club at IIT Bombay.
Skills: Java, Kubernetes, PostgreSQL
"""


def test_second_layout_is_redacted():
    text = "\n".join(ln.text for ln in redact_lines(lines_from_text(SECOND_RESUME)).lines)
    for leaked in ["Rahul", "Verma", "Austin", "78701", "rahul_verma", "555-0187", "Mr.", "He ", "IIT", "Bombay", "Texas"]:
        assert leaked not in text, f"{leaked!r} leaked into:\n{text}"
    for kept in ["MS in Computer Science", "Java, Kubernetes, PostgreSQL", "robotics club"]:
        assert kept in text
