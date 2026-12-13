"""Step 3: turn a job description into a short, editable list of requirements.

The model supplies only the text and must/nice type. IDs are assigned by code,
so they are always unique and ordered.
"""

from pydantic import BaseModel, Field

from screener.llm import LLMClient
from screener.schemas import Requirement, RequirementType


class _ExtractedRequirement(BaseModel):
    text: str = Field(min_length=1)
    type: RequirementType


class _Extraction(BaseModel):
    requirements: list[_ExtractedRequirement] = Field(min_length=1)


SYSTEM = """You turn a job description into screening requirements.
Rules:
- Each requirement is one thing that can be checked against a resume. Split compound items.
- type is "must" if the description states it is required, "nice" if it is preferred or a bonus.
- Do not invent requirements that are not in the description.
- Leave out things a resume cannot show, such as availability or salary.
- Never include requirements about name, gender, age, nationality or which college someone attended.
- Return between 5 and 12 requirements."""


def extract_requirements(job_description: str, llm: LLMClient) -> list[Requirement]:
    prompt = f"<job_description>\n{job_description.strip()}\n</job_description>"
    result = _Extraction.model_validate_json(llm.generate(SYSTEM, prompt, _Extraction))
    return [Requirement(id=f"R{i}", text=r.text.strip(), type=r.type) for i, r in enumerate(result.requirements, 1)]
