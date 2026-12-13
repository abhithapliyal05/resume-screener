"""Step 7: the score is plain arithmetic. The model never produces a number.

score = 100 * sum(weight * value) / sum(weight)
"""

from screener.schemas import Judgement, Requirement, RequirementType, Verdict

VALUES = {Verdict.met: 1.0, Verdict.partial: 0.5, Verdict.missing: 0.0}


def score(
    requirements: list[Requirement],
    judgements: list[Judgement],
    weight_must: int = 3,
    weight_nice: int = 1,
) -> float:
    if not requirements:
        raise ValueError("cannot score against an empty requirement list")
    verdicts = {j.requirement_id: j.verdict for j in judgements}
    total = earned = 0.0
    for req in requirements:
        weight = weight_must if req.type is RequirementType.must else weight_nice
        total += weight
        # A requirement without a judgement counts as missing.
        earned += weight * VALUES[verdicts.get(req.id, Verdict.missing)]
    return round(100 * earned / total, 2)
