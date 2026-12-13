import pymupdf as fitz
import pytest

# A synthetic resume packed with identity details. No real person.
SAMPLE_RESUME = """\
Priya Ramanathan
Chennai, Tamil Nadu 600042 | priya.r@example.com | +91 98765 43210
linkedin.com/in/priya-ramanathan | https://github.com/priyar
Date of Birth: 14/03/2003 | Gender: Female
Address: 12 Gandhi Road, Adyar
EDUCATION
B.Tech in Computer Science, Vellore Institute of Technology, 2021 - 2025
Higher secondary: Delhi Public School, 2021
EXPERIENCE
Backend Intern, Infosys, May 2024 - Jul 2024
Priya built REST APIs in Python and FastAPI; she reduced latency by 30%.
Led the Women in Tech chapter and mentored her juniors.
SKILLS
Python, SQL, Docker, ASP.NET, Node.js
"""


def make_pdf(text: str) -> bytes:
    doc = fitz.open()
    page = doc.new_page()
    y = 72
    for line in text.splitlines():
        page.insert_text((72, y), line, fontsize=10)
        y += 14
    data = doc.tobytes()
    doc.close()
    return data


@pytest.fixture
def sample_pdf() -> bytes:
    return make_pdf(SAMPLE_RESUME)


@pytest.fixture
def blank_pdf() -> bytes:
    doc = fitz.open()
    doc.new_page()
    data = doc.tobytes()
    doc.close()
    return data
