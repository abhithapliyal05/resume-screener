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

Then open http://127.0.0.1:8000/docs to try the endpoints in the browser.

| Endpoint | What it does |
|---|---|
| `POST /jobs` | Turns a job description into a requirement list |
| `PUT /jobs/{id}/requirements` | Edits that list, only before any resume is scored |
| `POST /jobs/{id}/resumes` | Uploads and scores PDFs (5 MB each at most) |
| `GET /jobs/{id}/ranking` | Ranked candidates; equal scores share a rank |
| `GET /candidates/{id}/evidence` | Verdicts, quotes and the redacted resume |
| `GET /health` | Status and configured model |

## Score resumes from the command line

```powershell
python data/samples/make_samples.py
python -m screener.cli data/samples/job.txt data/samples/strong.pdf data/samples/injection.pdf
```

The first run downloads the embedding model from Hugging Face.

## Evaluate

```powershell
python -m eval.run
```

Writes `eval/results/results.md`. On the free tier (500 requests a day) the full run takes about three days: run the same command again each day and finished work is replayed from the cache.

## Test

```powershell
pytest
```
