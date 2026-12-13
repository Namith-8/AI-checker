# python -m streamlit run app.py
import streamlit as st
import torch
import pandas as pd
import docx
import re
import io
from transformers import pipeline
from pypdf import PdfReader

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="AI Content Analyzer",
    page_icon="🔍",
    layout="wide"
)

MODEL_NAME = "openai-community/roberta-base-openai-detector"
MAX_FILE_SIZE_MB = 20
BATCH_SIZE = 16
CHUNK_TOKENS = 450

# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>
    .main {
        background-color: #f7f8fc;
    }

    .main-title {
        font-size: 38px;
        font-weight: 800;
        color: #172554;
        text-align: center;
    }

    .subtitle {
        text-align: center;
        color: #64748b;
        font-size: 16px;
        margin-bottom: 30px;
    }

    .metric-card {
        background: white;
        border: 1px solid #e2e8f0;
        padding: 22px;
        border-radius: 12px;
        text-align: center;
    }

    .metric-value {
        font-size: 30px;
        font-weight: 800;
        color: #1e293b;
    }

    .metric-label {
        font-size: 14px;
        color: #64748b;
    }

    .stProgress > div > div > div > div {
        background-color: #2563eb;
    }
</style>
""", unsafe_allow_html=True)


# ==========================================
# MODEL LOADING
# ==========================================

@st.cache_resource(show_spinner=False)
def load_detector():

    device = 0 if torch.cuda.is_available() else -1

    detector = pipeline(
        "text-classification",
        model=MODEL_NAME,
        device=device
    )

    return detector


# ==========================================
# DOCUMENT EXTRACTION
# ==========================================

def extract_docx(file):

    document = docx.Document(file)

    paragraphs = []

    # Extract ordinary paragraphs
    for paragraph in document.paragraphs:

        text = paragraph.text.strip()

        if len(text) >= 40:
            paragraphs.append(text)

    # Extract paragraphs inside tables too
    for table in document.tables:

        for row in table.rows:

            for cell in row.cells:

                for paragraph in cell.paragraphs:

                    text = paragraph.text.strip()

                    if len(text) >= 40:
                        paragraphs.append(text)

    return paragraphs


def extract_txt(file):

    raw = file.read()

    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")

    return [
        p.strip()
        for p in re.split(r"\n\s*\n", text)
        if len(p.strip()) >= 40
    ]


def extract_pdf(file):

    reader = PdfReader(file)
    paragraphs = []

    for page in reader.pages:

        text = page.extract_text() or ""
        text = re.sub(r"-\s*\n(?=\w)", "", text)

        for block in re.split(r"\n\s*\n+", text):

            paragraph = " ".join(
                line.strip()
                for line in block.splitlines()
                if line.strip()
            )

            if len(paragraph) >= 40:
                paragraphs.append(paragraph)

    return paragraphs


# ==========================================
# SPLIT LONG PARAGRAPHS INTO MODEL CHUNKS
# ==========================================

def split_into_chunks(text, tokenizer):

    token_ids = tokenizer.encode(
        text,
        add_special_tokens=False
    )

    chunks = []

    for start in range(0, len(token_ids), CHUNK_TOKENS):

        end = min(start + CHUNK_TOKENS, len(token_ids))

        if 0 < len(token_ids) - end < 20:
            end = len(token_ids)

        chunk_ids = token_ids[start:end]

        if len(chunk_ids) < 20:
            continue

        chunk_text = tokenizer.decode(
            chunk_ids,
            skip_special_tokens=True
        )

        chunks.append(chunk_text)

    return chunks


# ==========================================
# ANALYZE DOCUMENT
# ==========================================

def analyze_document(paragraphs, detector):

    tokenizer = detector.tokenizer
    chunks = []
    paragraph_totals = [
        {"weighted_score": 0.0, "words": 0}
        for _ in paragraphs
    ]

    for paragraph_index, paragraph in enumerate(paragraphs):

        for chunk in split_into_chunks(paragraph, tokenizer):
            chunks.append({
                "paragraph_index": paragraph_index,
                "text": chunk,
                "words": max(1, len(chunk.split()))
            })

    if not chunks:
        return []

    progress = st.progress(0)
    status = st.empty()
    total_batches = (len(chunks) + BATCH_SIZE - 1) // BATCH_SIZE

    for batch_start in range(0, len(chunks), BATCH_SIZE):

        batch = chunks[batch_start:batch_start + BATCH_SIZE]
        predictions = detector(
            [chunk["text"] for chunk in batch],
            batch_size=BATCH_SIZE,
            truncation=True,
            max_length=512
        )

        for prediction, chunk in zip(predictions, batch):

            label = prediction["label"].lower()
            confidence = float(prediction["score"])

            if label == "fake":
                ai_score = confidence

            elif label == "real":
                ai_score = 1 - confidence

            else:
                raise ValueError(
                    f"Unexpected model label: {label}"
                )

            totals = paragraph_totals[chunk["paragraph_index"]]
            totals["weighted_score"] += ai_score * chunk["words"]
            totals["words"] += chunk["words"]

        completed_batches = batch_start // BATCH_SIZE + 1
        progress.progress(completed_batches / total_batches)
        status.text(
            f"Analyzing batch {completed_batches} of {total_batches}..."
        )

    results = []

    for paragraph_index, (paragraph, totals) in enumerate(
        zip(paragraphs, paragraph_totals), start=1
    ):

        if not totals["words"]:
            continue

        paragraph_score = totals["weighted_score"] / totals["words"]

        results.append({
            "Paragraph": paragraph_index,
            "AI-like Signal": round(paragraph_score * 100, 2),
            "Analyzed Words": totals["words"],
            "Text": paragraph,
            "Assessment": (
                "Higher AI-like signal"
                if paragraph_score >= 0.65
                else "Lower AI-like signal"
            )
        })

    progress.empty()
    status.empty()

    return results


# ==========================================
# MAIN INTERFACE
# ==========================================

st.markdown(
    '<div class="main-title">'
    '🔍 AI Content Analyzer'
    '</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Upload a PDF, DOCX, or TXT document and analyze its text '
    'for AI-like writing patterns.'
    '</div>',
    unsafe_allow_html=True
)

st.divider()

# File upload
uploaded_file = st.file_uploader(
    "Upload your document",
    type=["pdf", "docx", "txt"],
    help="Maximum file size: 20 MB"
)

if uploaded_file:

    if uploaded_file.size > MAX_FILE_SIZE_MB * 1024 * 1024:

        st.error("File exceeds the 20 MB limit.")

        st.stop()

    st.success(
        f"Uploaded successfully: {uploaded_file.name}"
    )

    st.write("")

    if st.button(
        "🔍 Check for AI Content",
        type="primary",
        use_container_width=True
    ):

        try:

            with st.spinner("Extracting document text..."):

                if uploaded_file.name.lower().endswith(".docx"):

                    paragraphs = extract_docx(
                        uploaded_file
                    )

                elif uploaded_file.name.lower().endswith(".pdf"):

                    paragraphs = extract_pdf(
                        uploaded_file
                    )

                else:

                    paragraphs = extract_txt(
                        uploaded_file
                    )

            if not paragraphs:

                if uploaded_file.name.lower().endswith(".pdf"):
                    st.warning(
                        "No substantial selectable text was found in this PDF. "
                        "It may be image-only or scanned; OCR is not supported."
                    )
                else:
                    st.warning("No substantial text was found.")

                st.stop()

            st.info(
                f"Found {len(paragraphs)} paragraphs."
            )

            with st.spinner(
                "Loading AI detection model..."
            ):

                detector = load_detector()

            with st.spinner(
                "Analyzing your document..."
            ):

                results = analyze_document(
                    paragraphs,
                    detector
                )

            if not results:

                st.warning("No analyzable text found.")
                st.stop()

            # ==================================
            # CALCULATE DOCUMENT STATISTICS
            # ==================================

            df = pd.DataFrame(results)

            overall_score = (
                df["AI-like Signal"] *
                df["Analyzed Words"]
            ).sum() / df["Analyzed Words"].sum()

            flagged = df[
                df["AI-like Signal"] >= 65
            ]

            flagged_words = flagged["Analyzed Words"].sum()

            total_words = df["Analyzed Words"].sum()

            flagged_percentage = (
                flagged_words / total_words * 100
            )

            # ==================================
            # RESULTS
            # ==================================

            st.divider()

            st.header("📊 Analysis Results")

            col1, col2, col3 = st.columns(3)

            with col1:

                st.metric(
                    "Document AI-like Signal",
                    f"{overall_score:.1f}%"
                )

            with col2:

                st.metric(
                    "Higher-signal Paragraphs",
                    f"{len(flagged)} / {len(df)}"
                )

            with col3:

                st.metric(
                    "Words in Flagged Paragraphs",
                    f"{flagged_percentage:.1f}%"
                )

            st.write("")

            st.subheader("Document Analysis")

            st.progress(
                min(overall_score / 100, 1.0)
            )

            st.caption(
                f"Experimental signal from {MODEL_NAME}; it is not a calibrated "
                "probability or the percentage of text written by AI. Different "
                "detectors can give very different scores for the same document."
            )

            # ==================================
            # PARAGRAPH RESULTS
            # ==================================

            st.divider()

            st.header("📝 Paragraph-by-Paragraph Results")

            for _, row in df.iterrows():

                score = row["AI-like Signal"]

                with st.expander(
                    f"Paragraph {row['Paragraph']} "
                    f"— {score:.1f}% AI-like signal"
                ):

                    st.write(row["Text"])

                    st.progress(score / 100)

                    st.caption(
                        f"{row['Analyzed Words']} analyzed words | "
                        f"{row['Assessment']}"
                    )

            # ==================================
            # DOWNLOAD CSV REPORT
            # ==================================

            st.divider()

            st.header("📥 Download Your Report")

            report = df[
                [
                    "Paragraph",
                    "AI-like Signal",
                    "Analyzed Words",
                    "Assessment",
                    "Text"
                ]
            ]

            csv_data = report.to_csv(
                index=False
            ).encode("utf-8-sig")

            st.download_button(
                label="Download Detailed CSV Report",
                data=csv_data,
                file_name="ai_analysis_report.csv",
                mime="text/csv",
                use_container_width=True
            )

            # ==================================
            # DISCLAIMER
            # ==================================

            st.warning(
                "IMPORTANT: AI detection is inherently "
                "unreliable. These results are experimental "
                "text-classifier signals, not proof that "
                "a human or AI wrote any passage. "
                "Do not use them alone to make academic "
                "misconduct decisions."
            )

        except Exception as error:

            st.error(
                f"An error occurred: {str(error)}"
            )

st.divider()

st.caption(
    "AI Content Analyzer | Experimental document analysis"
)
