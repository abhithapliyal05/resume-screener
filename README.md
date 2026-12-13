# Resume Screener

Explainable, bias-tested resume screening. Every score comes with the requirements that were met and a quoted line from the resume as evidence, and the system is evaluated for accuracy against a hand ranking and for sensitivity to names, pronouns and colleges.

Work in progress. See `PROJECT_BRIEF.md` for the design.

## Setup on Windows (PowerShell)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m spacy download en_core_web_sm
Copy-Item .env.example .env   # then put your Gemini key in .env
```

## Run

```powershell
uvicorn screener.api:app --reload
```

Then open http://127.0.0.1:8000/health.

## Score resumes from the command line

```powershell
python data/samples/make_samples.py
python -m screener.cli data/samples/job.txt data/samples/strong.pdf data/samples/injection.pdf
```

The first run downloads the embedding model from Hugging Face.

## Test

```powershell
pytest
```
