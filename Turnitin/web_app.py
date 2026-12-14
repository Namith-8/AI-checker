"""Turnitin-style AI writing checker - local web interface.

    python -m streamlit run web_app.py
"""
import csv
import hashlib
import io
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

from ai_check import (
    DISCLAIMER,
    MIN_QUALIFYING_WORDS,
    MODES,
    CalibratedDetector,
    Report,
    _txt_paragraphs,
    analyze_paragraphs,
    extract_uploaded_paragraphs,
)
from report_html import render_html

MAX_FILE_SIZE_MB = 20


@st.cache_resource(show_spinner=False)
def get_detector(mode: str) -> CalibratedDetector:
    return CalibratedDetector(mode)


def _csv_safe(text: str) -> str:
    return "'" + text if text.lstrip().startswith(("=", "+", "-", "@")) else text


def sentence_csv(report: Report) -> bytes:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["Paragraph", "Sentence", "Words", "Qualifying", "P(AI) %", "Flagged"])
    for s in report.sentences:
        w.writerow([s.paragraph + 1, _csv_safe(s.text), s.words, s.qualifying,
                    "" if s.ai_prob is None else round(s.ai_prob * 100, 1), s.flagged])
    return buf.getvalue().encode("utf-8-sig")


st.set_page_config(page_title="AI Writing Checker", page_icon="🔍", layout="wide")
st.title("AI Writing Checker")
st.caption("A Turnitin-style AI writing check. Detection runs on this app's own server; your document "
           "is not sent to any third-party AI service and is not stored.")

with st.sidebar:
    st.header("Settings")
    mode = st.radio("Detector", ["fast", "thorough"], horizontal=True,
                    format_func={"fast": "Fast", "thorough": "Thorough"}.get,
                    help="Fast: RoBERTa-base, ~5x quicker. Thorough: DeBERTa-v3-large, more accurate on "
                         "borderline text but much slower (the first Thorough check also loads a 1.7 GB model).")
    threshold = st.slider("Sentence flag threshold", 0.05, 0.99, float(MODES[mode][3]), 0.01, key=f"thr_{mode}",
                          help="The calibrated default keeps false positives on human writing low. "
                               "Lower = catches more AI, but flags more human writing.")
    st.divider()
    st.caption(DISCLAIMER)

tab_file, tab_text = st.tabs(["Upload a document", "Paste text"])
paragraphs, source, key = None, None, None

with tab_file:
    up = st.file_uploader("PDF, DOCX or TXT", type=["pdf", "docx", "txt"], max_upload_size=MAX_FILE_SIZE_MB)
    if up is not None and st.button("Check document", type="primary", key="go_file"):
        content = up.getvalue()
        try:
            paragraphs = extract_uploaded_paragraphs(up.name, content)
            source, key = up.name, hashlib.sha256(content).hexdigest()
        except Exception as err:  # noqa: BLE001 - show any parser failure to the user
            st.error(f"Could not read this document: {err}")

with tab_text:
    pasted = st.text_area("Paste text (separate paragraphs with a blank line)", height=260)
    st.caption(f"{len(pasted.split())} words · at least {MIN_QUALIFYING_WORDS} needed for a score")
    if st.button("Check text", type="primary", key="go_text") and pasted.strip():
        paragraphs, source = _txt_paragraphs(pasted), "Pasted text"
        key = hashlib.sha256(pasted.encode()).hexdigest()

if paragraphs is not None:
    with st.spinner("Loading the detector (only slow the first time)..."):
        detector = get_detector(mode)
    bar = st.progress(0.0, text="Scoring...")
    report = analyze_paragraphs(paragraphs, detector, source, threshold=threshold,
                                progress=lambda d, t: bar.progress(d / t, text=f"Scoring window {d} of {t}"))
    bar.empty()
    st.session_state["report"] = report

report: Report | None = st.session_state.get("report")
if report is not None:
    # Re-apply the threshold live, without re-running the models.
    if report.threshold != threshold:
        for s in report.sentences:
            s.flagged = s.ai_prob is not None and s.ai_prob >= threshold
        report.flagged_words = sum(s.words for s in report.sentences if s.flagged)
        report.ai_percent = 100 * report.flagged_words / report.qualifying_words if report.qualifying_words else 0
        report.threshold = threshold

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("AI writing score", report.display_score)
    c2.metric("Exact share flagged", f"{report.ai_percent:.1f}%")
    c3.metric("Qualifying words", report.qualifying_words)
    c4.metric("Time", f"{report.seconds:.0f}s")

    page = render_html(report)
    components.html(page, height=900, scrolling=True)

    d1, d2 = st.columns(2)
    stem = Path(report.source).stem.replace(" ", "_")
    d1.download_button("Download HTML report", page.encode("utf-8"), f"{stem}_ai_report.html", "text/html",
                       width="stretch")
    d2.download_button("Download sentence CSV", sentence_csv(report), f"{stem}_sentences.csv", "text/csv",
                       width="stretch")

st.divider()
st.caption("Made by Namith Chandrashekar")
