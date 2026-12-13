"""Streamlit front end. It only calls the REST API; no screening logic lives here.

    uvicorn screener.api:app            # terminal 1
    streamlit run ui/app.py             # terminal 2
"""

import os

import requests
import streamlit as st

API = os.environ.get("SCREENER_API", "http://127.0.0.1:8000")
# Scoring makes one model call per requirement, paced to the free-tier limit.
TIMEOUT = 900
ICONS = {"met": "✅", "partial": "🟡", "missing": "❌"}


def call(method: str, path: str, **kwargs):
    """Call the API, showing a readable message and stopping the run on failure."""
    try:
        response = requests.request(method, API + path, timeout=TIMEOUT, **kwargs)
    except requests.RequestException as exc:
        st.error(f"Cannot reach the API at {API}. Is it running? ({type(exc).__name__})")
        st.stop()
    if not response.ok:
        try:
            detail = response.json().get("detail")
        except ValueError:
            detail = response.text
        st.error(f"API error {response.status_code}: {detail}")
        st.stop()
    return response.json()


st.set_page_config(page_title="Resume Screener", layout="wide")
st.title("Resume Screener")
st.caption("Helps build a shortlist and shows its evidence. It does not decide who is rejected.")

# --- 1. Job description -------------------------------------------------------
st.header("1. Job description")
description = st.text_area("Paste the job description", height=200)
if st.button("Extract requirements", disabled=len(description.strip()) < 20):
    with st.spinner("Reading the job description..."):
        job = call("POST", "/jobs", json={"description": description})
    st.session_state.job = job
    st.session_state.pop("uploads", None)

job = st.session_state.get("job")
if not job:
    st.stop()

# --- 2. Requirements ----------------------------------------------------------
st.header("2. Requirements")
ranking = call("GET", f"/jobs/{job['job_id']}/ranking")["candidates"]
locked = bool(ranking)
if locked:
    st.info("Locked: resumes are already scored against this list. Extract again to start a new job.")
else:
    st.write("Edit before scoring. `must` weighs 3, `nice` weighs 1.")

edited = st.data_editor(
    job["requirements"],
    key=f"requirements-{job['job_id']}",
    num_rows="fixed" if locked else "dynamic",
    disabled=locked,
    column_config={
        "id": st.column_config.TextColumn("ID", disabled=True),
        "text": st.column_config.TextColumn("Requirement", width="large", required=True),
        "type": st.column_config.SelectboxColumn("Type", options=["must", "nice"], required=True, default="nice"),
    },
)
if not locked and st.button("Save changes"):
    rows = [r for r in edited if (r.get("text") or "").strip()]
    # New rows have no id yet; give each the next unused number.
    used = {r["id"] for r in rows if r.get("id")}
    number = 1
    for row in rows:
        if not row.get("id"):
            while f"R{number}" in used:
                number += 1
            row["id"] = f"R{number}"
            used.add(row["id"])
    saved = call("PUT", f"/jobs/{job['job_id']}/requirements", json={"requirements": rows})
    st.session_state.job = saved
    st.success("Saved.")

# --- 3. Resumes ---------------------------------------------------------------
st.header("3. Resumes")
files = st.file_uploader("PDF resumes (text PDFs only, no scans)", type="pdf", accept_multiple_files=True)
if st.button("Score resumes", disabled=not files):
    with st.spinner("Scoring..."):
        payload = [("files", (f.name, f.getvalue(), "application/pdf")) for f in files]
        st.session_state.uploads = call("POST", f"/jobs/{job['job_id']}/resumes", files=payload)["results"]
    st.rerun()  # so the ranking and the requirement lock update

for result in st.session_state.get("uploads", []):
    if result["error"]:
        st.warning(f"{result['filename']}: {result['error']}")

if not ranking:
    st.stop()

# --- 4. Ranking and evidence --------------------------------------------------
st.header("4. Ranking")
st.dataframe(
    [
        {"Rank": c["rank"], "File": c["filename"], "Score": c["score"], "Needs review": c["flagged"] or ""}
        for c in ranking
    ],
    hide_index=True,
)

st.header("5. Evidence")
chosen = st.selectbox("Candidate", ranking, format_func=lambda c: f"{c['rank']}. {c['filename']} ({c['score']})")
detail = call("GET", f"/candidates/{chosen['candidate_id']}/evidence")

left, right = st.columns([3, 2])
cited: set[int] = set()
with left:
    for item in detail["evidence"]:
        requirement, judgement = item["requirement"], item["judgement"]
        cited.update(judgement["line_ids"])
        st.markdown(f"{ICONS[judgement['verdict']]} **{requirement['text']}** ({requirement['type']})")
        if judgement["quote"]:
            lines = ", ".join(map(str, judgement["line_ids"]))
            st.caption(f"Line {lines}")
            st.code(judgement["quote"], language=None, wrap_lines=True)
        if judgement["flagged"]:
            st.warning("The evidence failed verification twice, so this was scored as missing. Check by hand.")
with right:
    st.subheader("What the model saw")
    st.caption("Redacted text. ▶ marks a line used as evidence.")
    # st.text / st.code never interpret the resume as Markdown or HTML.
    st.code(
        "\n".join(f"{'▶' if ln['id'] in cited else ' '} {ln['id']:>3}  {ln['text']}" for ln in detail["lines"]),
        language=None,
        wrap_lines=True,
    )
