"""Score one resume from the command line and print the evidence table.

    python -m screener.cli data/samples/job.txt data/samples/resume.pdf
"""

import argparse
from pathlib import Path

from screener.config import get_settings
from screener.extraction import extract_requirements
from screener.llm import build_llm
from screener.parsing import parse_pdf
from screener.pipeline import screen
from screener.retrieval import get_embedder


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path, help="job description as a text file")
    parser.add_argument("resumes", type=Path, nargs="+", help="one or more resume PDFs")
    args = parser.parse_args()

    settings = get_settings()
    llm = build_llm(settings)
    embedder = get_embedder(settings.embedding_model)
    requirements = extract_requirements(args.job.read_text(encoding="utf-8"), llm)

    for path in args.resumes:
        result = screen(parse_pdf(path.read_bytes()), requirements, llm, embedder, settings)
        by_id = {j.requirement_id: j for j in result.judgements}
        print(f"\n{path.name}: {result.score} / 100")
        for req in requirements:
            j = by_id[req.id]
            flag = "  [FLAGGED: evidence failed verification]" if j.flagged else ""
            print(f"  {req.id:<4}{req.type.value:<5}{j.verdict.value:<8}{req.text}{flag}")
            if j.quote:
                print(f'        line {",".join(map(str, j.line_ids))}: "{j.quote}"')


if __name__ == "__main__":
    main()
