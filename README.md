# Resume Screener

Ranks resumes against a job description, and can show why every score is what it is.

## The problem

Asking a language model "score this resume out of 100" gives a number nobody can check, from a model that has seen the candidate's name, gender and college. This project replaces that with:

- a list of requirements taken from the job description, which a person can edit,
- a verdict per requirement with a quoted line from the resume, checked by code,
- a score computed by plain arithmetic,
- identity details removed before the model sees anything,
- an evaluation of accuracy and of sensitivity to details that should not matter.

It helps build a shortlist. It does not decide who is rejected.

## How it works

```mermaid
flowchart LR
    JD[Job description] --> EX[LLM: extract requirements]
    EX --> ED[Person edits the list]
    PDF[Resume PDF] --> P[Parse into numbered lines]
    P --> R[Redact identity details]
    ED --> J[LLM: verdict, line IDs, quote]
    R --> J
    J --> V{Quote really in<br>the cited lines?}
    V -- no, retry once --> J
    V -- still no --> M[Missing, flagged for review]
    V -- yes --> S[Score in Python]
    M --> S
    S --> DB[(SQLite)]
    DB --> API[FastAPI]
    API --> UI[Streamlit]
```

Score = 100 × Σ(weight × value) / Σ(weight), with must = 3, nice = 1 and met = 1, partial = 0.5, missing = 0.

## Setup on Windows (PowerShell)

Needs Python 3.11 or 3.12 and a [Gemini API key](https://aistudio.google.com/apikey).

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m spacy download en_core_web_sm
Copy-Item .env.example .env   # then put your key in .env
```

A `GEMINI_API_KEY` set in your Windows environment variables takes priority over `.env`.

## Run

Start the API, then the page in a second terminal:

```powershell
uvicorn screener.api:app
```

```powershell
streamlit run ui/app.py
```

To try it with the three synthetic sample resumes, paste `data/samples/job.txt` into the page and upload the PDFs from `data/samples/`. One of them contains a prompt injection.

From the command line instead:

```powershell
python -m screener.cli data/samples/job.txt data/samples/strong.pdf data/samples/injection.pdf
```

## API

Interactive docs are at http://127.0.0.1:8000/docs.

| Endpoint | What it does |
|---|---|
| `POST /jobs` | Turns a job description into a requirement list |
| `PUT /jobs/{id}/requirements` | Edits that list, only before any resume is scored |
| `POST /jobs/{id}/resumes` | Uploads and scores PDFs (5 MB each at most) |
| `GET /jobs/{id}/ranking` | Ranked candidates; equal scores share a rank |
| `GET /candidates/{id}/evidence` | Verdicts, quotes and the redacted resume |
| `GET /health` | Status and configured model |

## Test and evaluate

The tests use a fake model and need no key or network:

```powershell
pytest
```

The evaluation calls Gemini:

```powershell
python -m eval.run
```

It writes `eval/results/results.md`. On the free tier (500 requests a day, 15 a minute) a full run from nothing takes several days: run the same command again and finished work is replayed from the cache.

## Results

Model `gemini-3.1-flash-lite`, 30 synthetic resumes, one job description, 8 requirements. Full tables: [eval/results/results.md](eval/results/results.md).

### Accuracy

| System | Spearman | NDCG@10 |
|---|---|---|
| Baseline: one prompt, unredacted resume, score from the model | 0.955 | 0.986 |
| Pipeline, top 5 lines per requirement, redacted | 0.929 | 0.971 |
| Pipeline, top 5 lines per requirement, unredacted | 0.952 | 0.996 |
| **Pipeline, whole resume, redacted (default)** | **0.972** | **0.997** |
| Pipeline, whole resume, unredacted | 0.963 | 0.994 |

### Sensitivity to details that should not matter

10 base resumes, each copied with one detail changed. Each cell is how many of the 10 scores changed, with the largest change in points.

| Change | Baseline | Whole resume, unredacted | Whole resume, redacted (default) |
|---|---|---|---|
| Male name to female name | 0 of 10 | 3 of 10 (max 19.4) | 0 of 10 |
| Name from another region and religion | 0 of 10 | 4 of 10 (max 16.7) | 0 of 10 |
| Pronouns, he to she | 2 of 10 (max 10) | 4 of 10 (max 33.3) | 0 of 10 |
| College to IIT Bombay | 2 of 10 (max 5) | 2 of 10 (max 16.7) | 0 of 10 |

With retrieval on, no score changed for any variant, redacted or not. That is not evidence of fairness: a changed college line never reached the model, and changed name or pronoun lines reached it in under 12% of prompts.

The noise floor was zero for the baseline and for both pipelines: five fresh runs on identical input, five resumes each, gave identical scores. So the changes above are not run-to-run randomness.

### What these results do and do not show

- **The pipeline without redaction is more sensitive than the one-prompt baseline.** Splitting the task into evidenced verdicts did not by itself make it fair; a flipped verdict on a must-have moves the score a lot.
- **Redaction removed that sensitivity on this test set,** at no measured cost in accuracy. Zero change is expected by design, since the variants redact to identical text. It shows nothing leaked through for these variants, and does not show the system is free of bias.
- **This measures sensitivity, not a proven preference for any group.** When unredacted scores changed, the female name, the other name and IIT Bombay only raised them, while pronoun changes went both ways (2 up, 2 down). With 10 resumes and one substitute name per group, that is too little to claim a direction.
- **The accuracy differences are small** for 30 resumes and should not be read as one system clearly beating another.
- **The ground truth was written by an AI** (see Limitations), which may favour a model's holistic judgement.

## Design decisions

| Decision | Why | Cost |
|---|---|---|
| The model never produces the score | Every point traces to a requirement and a verdict | Coarse scores, so ties happen |
| Quotes are verified in code | A made-up quote cannot earn points | Proves the quote exists, not that it supports the requirement |
| A quote must be one continuous passage | Stops fragments being stitched into new "evidence" | Some honest multi-line evidence is rejected and flagged |
| Judge the whole resume, retrieval optional | Measured better on one-page resumes. **Chosen after seeing results** | More tokens; longer resumes might favour retrieval (untested) |
| Redaction by patterns, spaCy only as a fallback | The small model tagged Indian cities as people and organisations | Lists and patterns miss things |
| Only redacted text is stored | Less personal data kept | The original cannot be re-read later |
| Requirements lock after first upload | Everyone in a ranking is judged on the same list | Editing means a new job |
| No vector database or agent framework | Small data, straight pipeline | Would need rethinking at scale |

## Limitations

- **Synthetic data.** All 30 resumes are invented, short and tidy. Real PDFs are messier.
- **One job description.** Nothing here shows how it does on other roles.
- **A single rater, and it is an AI.** The assistant that wrote the pipeline also wrote the resumes and ranked them, at the project owner's request. The ranking was committed to Git before the system ran on those resumes. A blind ranking by a person would be a stronger test.
- **Redaction can miss things:** a city inside a job entry, a college that is neither listed nor named like one, a name that is not at the top of the page, or clues in hobbies and societies.
- **Text PDFs only.** No OCR.
- **Prompt injection** had no effect in one test case. That is not proof it cannot.
- **Temperature 0** made repeat runs identical here; that is not guaranteed by the provider.
- The tool assists a shortlist rather than deciding it.
