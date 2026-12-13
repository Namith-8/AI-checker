import csv
import hashlib
import io
from pathlib import Path

import streamlit as st

from ai_check import (
    ChunkResult,
    LocalHFBackend,
    chunk_text,
    extract_uploaded_text,
    score_chunks,
)

MODEL_NAME = "Hello-SimpleAI/chatgpt-detector-roberta"
MAX_FILE_SIZE_MB = 20
DEFAULT_CHUNK_WORDS = 300


@st.cache_resource(show_spinner=False)
def load_detector(model_name: str) -> LocalHFBackend:
    return LocalHFBackend(model_name)


def _csv_safe_text(text: str) -> str:
    if text.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + text
    return text


def show_report(
    filename: str,
    results: list[ChunkResult],
    threshold: float,
    chunk_words: int,
) -> None:
    total_words = sum(result.words for result in results)
    if total_words == 0:
        st.warning("No words were available to analyze.")
        return

    overall_score = sum(result.ai_prob * result.words for result in results) / total_words
    flagged = [result for result in results if result.ai_prob >= threshold]
    flagged_words = sum(result.words for result in flagged)
    flagged_percentage = flagged_words / total_words * 100

    st.header("Analysis summary")
    score_column, flagged_column, words_column = st.columns(3)
    score_column.metric("Overall AI-like signal", f"{overall_score * 100:.1f}%")
    flagged_column.metric("Flagged segments", f"{len(flagged)} / {len(results)}")
    words_column.metric("Words in flagged segments", f"{flagged_percentage:.1f}%")
    st.caption(
        "The overall score is a word-weighted average of this model's signals. "
        "It is not the percentage of the document written by AI."
    )

    st.subheader("Segment-by-segment report")
    st.dataframe(
        [
            {
                "Segment": result.index,
                "Words": result.words,
                "AI-like signal": f"{result.ai_prob * 100:.1f}%",
                "Assessment": "Flagged for review" if result.ai_prob >= threshold else "Below threshold",
            }
            for result in results
        ],
        hide_index=True,
        width="stretch",
    )

    st.markdown("#### Text and detection signals")
    for result in results:
        assessment = "Flagged for review" if result.ai_prob >= threshold else "Below threshold"
        with st.expander(
            f"Segment {result.index} — {result.ai_prob * 100:.1f}% AI-like signal · {assessment}"
        ):
            st.text(result.text)
            st.caption(f"{result.words} words · {assessment}")

    report = io.StringIO()
    writer = csv.writer(report)
    writer.writerow(["Segment", "AI-like signal (%)", "Words", "Assessment", "Text"])
    for result in results:
        writer.writerow(
            [
                result.index,
                round(result.ai_prob * 100, 1),
                result.words,
                "Flagged for review" if result.ai_prob >= threshold else "Below threshold",
                _csv_safe_text(result.text),
            ]
        )

    st.download_button(
        "Download detailed CSV report",
        data=report.getvalue().encode("utf-8-sig"),
        file_name=f"{Path(filename).stem}_analysis.csv",
        mime="text/csv",
        width="stretch",
    )
    st.caption(f"Analyzed in segments of about {chunk_words} words using {MODEL_NAME}.")


st.set_page_config(page_title="AI Content Analyzer", page_icon="🔍", layout="wide")
st.title("AI Content Analyzer")
st.write("Upload a document to review its text segment by segment.")
st.warning(
    "Experimental only: AI detectors can produce false positives and false negatives. "
    "These scores are not proof of authorship; do not use them alone for academic or "
    "employment decisions."
)

with st.sidebar:
    threshold_percent = st.slider(
        "Flag segments at or above",
        min_value=10,
        max_value=90,
        value=50,
        step=5,
        format="%d%%",
    )
    chunk_words = st.number_input(
        "Approximate words per segment",
        min_value=100,
        max_value=500,
        value=DEFAULT_CHUNK_WORDS,
        step=50,
    )

threshold = threshold_percent / 100

uploaded_file = st.file_uploader(
    "Choose a PDF, DOCX, or TXT document",
    type=["pdf", "docx", "txt"],
    help=f"Maximum size: {MAX_FILE_SIZE_MB} MB. Scanned PDFs without selectable text need OCR first.",
    max_upload_size=MAX_FILE_SIZE_MB,
)

if uploaded_file is None:
    st.info("Select a PDF, DOCX, or TXT file to get started.")
else:
    if uploaded_file.size > MAX_FILE_SIZE_MB * 1024 * 1024:
        st.error(f"The file is larger than the {MAX_FILE_SIZE_MB} MB limit.")
        st.session_state.pop("analysis", None)
        st.session_state.pop("analysis_fingerprint", None)
    else:
        file_content = uploaded_file.getvalue()
        fingerprint = hashlib.sha256(file_content).hexdigest()

        if st.session_state.get("analysis_fingerprint") != fingerprint:
            st.session_state.pop("analysis", None)

        st.caption(f"Selected: {uploaded_file.name} ({uploaded_file.size / 1024:.1f} KB)")
        if st.button("Analyze document", type="primary"):
            extracted_text: str | None
            try:
                extracted_text = extract_uploaded_text(uploaded_file.name, file_content)
            except (ImportError, OSError, ValueError) as error:
                st.error(f"Could not read this document: {error}")
                extracted_text = None

            if extracted_text is not None:
                chunks = chunk_text(extracted_text, int(chunk_words))
                if not extracted_text.strip():
                    if uploaded_file.name.lower().endswith(".pdf"):
                        st.warning(
                            "No selectable text was found. If this is a scanned PDF, "
                            "run OCR before analysis."
                        )
                    else:
                        st.warning("No text could be extracted from this document.")
                    st.session_state.pop("analysis", None)
                elif not chunks:
                    st.warning("No analyzable text was found in this document.")
                    st.session_state.pop("analysis", None)
                else:
                    st.info(f"Found {len(chunks)} text segments. The first run downloads the model.")
                    with st.spinner("Loading the local AI-detection model..."):
                        detector = load_detector(MODEL_NAME)
                    with st.spinner(f"Analyzing {len(chunks)} segments..."):
                        results = score_chunks(chunks, detector)
                    st.session_state["analysis"] = {
                        "filename": uploaded_file.name,
                        "results": results,
                        "chunk_words": int(chunk_words),
                    }
                    st.session_state["analysis_fingerprint"] = fingerprint

        analysis = st.session_state.get("analysis")
        if analysis and st.session_state.get("analysis_fingerprint") == fingerprint:
            show_report(
                analysis["filename"],
                analysis["results"],
                threshold,
                analysis["chunk_words"],
            )

st.divider()
st.caption("Made by Namith Chandrashekar")
