"""ai_check.py - estimate how "AI-like" a document looks.

Usage:
    python ai_check.py essay.docx                     # free local model (default)
    python ai_check.py paper.pdf --backend gptzero    # GPTZero API (needs GPTZERO_API_KEY)
    python ai_check.py notes.txt --chunk-words 250 --json
    python -m streamlit run web_app.py                 # local browser interface

The result is an ESTIMATE from a statistical classifier. AI detectors (Turnitin's
included) give false positives, and this number will not match Turnitin's.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from dataclasses import dataclass, asdict
from io import BytesIO
from pathlib import Path
from typing import Protocol

DISCLAIMER = (
    "NOTE: This is an estimate from an automated detector, not proof. AI detectors, "
    "Turnitin's included, are unreliable and produce false positives (especially on "
    "formal, technical or non-native-English writing). This number will not match Turnitin's."
)


# --------------------------------------------------------------------------- #
# Text extraction
# --------------------------------------------------------------------------- #
def _extract_text(ext: str, source: Path | BytesIO) -> str:
    if ext == ".txt":
        if isinstance(source, Path):
            return source.read_text(encoding="utf-8", errors="replace")
        return source.read().decode("utf-8", errors="replace")
    if ext == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(source) if isinstance(source, Path) else source)
        return "\n\n".join((page.extract_text() or "") for page in reader.pages)
    if ext == ".docx":
        import docx  # python-docx

        d = docx.Document(str(source) if isinstance(source, Path) else source)
        parts = [p.text for p in d.paragraphs]
        for table in d.tables:
            for row in table.rows:
                parts.append(" | ".join(cell.text for cell in row.cells))
        return "\n\n".join(parts)
    raise ValueError(f"Unsupported file type '{ext}'. Use .pdf, .docx or .txt")


def extract_text(path: Path) -> str:
    return _extract_text(path.suffix.lower(), path)


def extract_uploaded_text(filename: str, content: bytes) -> str:
    return _extract_text(Path(filename).suffix.lower(), BytesIO(content))


# --------------------------------------------------------------------------- #
# Chunking: ~N words per chunk, breaking on sentence ends where possible
# --------------------------------------------------------------------------- #
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")


def chunk_text(text: str, target_words: int = 300) -> list[str]:
    text = re.sub(r"[ \t]+", " ", text)
    sentences = [s.strip() for s in _SENT_SPLIT.split(text) if s.strip()]
    chunks: list[str] = []
    current: list[str] = []
    count = 0
    for sent in sentences:
        words = sent.split()
        # Very long "sentence" (e.g. PDF text with no punctuation): hard-split it.
        while len(words) > target_words:
            if current:
                chunks.append(" ".join(current))
                current, count = [], 0
            chunks.append(" ".join(words[:target_words]))
            words = words[target_words:]
        if count + len(words) > target_words and current:
            chunks.append(" ".join(current))
            current, count = [], 0
        current.append(" ".join(words))
        count += len(words)
    if current:
        # Merge a tiny tail into the previous chunk so it isn't scored on its own.
        if chunks and count < target_words // 3:
            chunks[-1] = chunks[-1] + " " + " ".join(current)
        else:
            chunks.append(" ".join(current))
    return [c for c in chunks if c.strip()]


# --------------------------------------------------------------------------- #
# Backends: each returns P(AI) in [0, 1] for one chunk of text
# --------------------------------------------------------------------------- #
class LocalHFBackend:
    """Open-source RoBERTa detector from Hugging Face, run on your machine.

    Default model: Hello-SimpleAI/chatgpt-detector-roberta
    (config.json id2label = {0: "Human", 1: "ChatGPT"}). Trained on HC3 (2023
    ChatGPT answers), so it is weaker on newer models and other writing styles.
    """

    name = "local"

    # Label names that mean "AI-written" for known detectors.
    AI_LABELS = {"chatgpt", "ai", "fake", "machine", "generated", "label_1"}

    def __init__(self, model_name: str):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.eval()
        id2label = {int(k): v for k, v in self.model.config.id2label.items()}
        ai_ids = [i for i, lab in id2label.items() if lab.lower() in self.AI_LABELS]
        if len(ai_ids) != 1:
            raise RuntimeError(
                f"Can't tell which label means AI for {model_name}: {id2label}"
            )
        self.ai_index = ai_ids[0]
        self.max_len = min(512, getattr(self.tokenizer, "model_max_length", 512))

    def score(self, text: str) -> float:
        inputs = self.tokenizer(
            text, return_tensors="pt", truncation=True, max_length=self.max_len
        )
        with self.torch.no_grad():
            logits = self.model(**inputs).logits
        probs = self.torch.softmax(logits, dim=-1)[0]
        return float(probs[self.ai_index])


class GPTZeroBackend:
    """GPTZero API (https://docs.gptzero.me).

    POST https://api.gptzero.me/v2/predict/text, header x-api-key, body {"document": text}.
    Reads documents[0].class_probabilities.ai and predicted_class.
    Each chunk is a separate request, so this uses API credits per chunk.
    """

    name = "gptzero"
    URL = "https://api.gptzero.me/v2/predict/text"

    def __init__(self):
        import requests

        self.requests = requests
        self.api_key = os.environ.get("GPTZERO_API_KEY")
        if not self.api_key:
            raise RuntimeError(
                "GPTZERO_API_KEY is not set. In PowerShell:  $env:GPTZERO_API_KEY = '<your key>'"
            )
        self.last_class: str | None = None

    def score(self, text: str) -> float:
        resp = self.requests.post(
            self.URL,
            headers={"x-api-key": self.api_key, "Content-Type": "application/json",
                     "Accept": "application/json"},
            json={"document": text},
            timeout=60,
        )
        if resp.status_code in (401, 403):
            raise RuntimeError(f"GPTZero rejected the API key (HTTP {resp.status_code}).")
        if resp.status_code != 200:
            raise RuntimeError(f"GPTZero error HTTP {resp.status_code}: {resp.text[:300]}")
        doc = resp.json()["documents"][0]
        self.last_class = doc.get("predicted_class")
        return float(doc["class_probabilities"]["ai"])


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
@dataclass
class ChunkResult:
    index: int
    words: int
    ai_prob: float
    preview: str
    label: str | None = None
    text: str = ""


class ScoringBackend(Protocol):
    def score(self, text: str) -> float: ...


def score_chunks(chunks: list[str], backend: ScoringBackend) -> list[ChunkResult]:
    results: list[ChunkResult] = []
    for i, chunk in enumerate(chunks, 1):
        probability = backend.score(chunk)
        results.append(
            ChunkResult(
                i,
                len(chunk.split()),
                probability,
                chunk[:70].replace("\n", " "),
                getattr(backend, "last_class", None),
                chunk,
            )
        )
    return results


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Estimate the AI-generated percentage of a document.")
    ap.add_argument("file", type=Path, help="Path to a .pdf, .docx or .txt file")
    ap.add_argument("--backend", choices=["local", "gptzero"], default="local")
    ap.add_argument("--model", default="Hello-SimpleAI/chatgpt-detector-roberta",
                    help="Hugging Face model id for the local backend")
    ap.add_argument("--chunk-words", type=int, default=300)
    ap.add_argument("--threshold", type=float, default=0.5,
                    help="Chunk is flagged as AI if P(AI) >= this (default 0.5)")
    ap.add_argument("--json", action="store_true", help="Print results as JSON")
    args = ap.parse_args(argv)

    if not args.file.is_file():
        print(f"File not found: {args.file}", file=sys.stderr)
        return 2

    text = extract_text(args.file)
    chunks = chunk_text(text, args.chunk_words)
    if not chunks:
        print("No text found (a scanned PDF needs OCR first).", file=sys.stderr)
        return 1

    try:
        backend = GPTZeroBackend() if args.backend == "gptzero" else LocalHFBackend(args.model)
    except RuntimeError as e:
        print(e, file=sys.stderr)
        return 2

    results: list[ChunkResult] = []
    for i, chunk in enumerate(chunks, 1):
        if not args.json:
            print(f"  scoring chunk {i}/{len(chunks)}...", end="\r", file=sys.stderr)
        p = backend.score(chunk)
        results.append(ChunkResult(i, len(chunk.split()), p, chunk[:70].replace("\n", " "),
                                   getattr(backend, "last_class", None), chunk))

    total_words = sum(r.words for r in results)
    weighted = sum(r.ai_prob * r.words for r in results) / total_words
    flagged_words = sum(r.words for r in results if r.ai_prob >= args.threshold)
    flagged_pct = flagged_words / total_words

    if args.json:
        print(json.dumps({
            "file": str(args.file), "backend": backend.name, "total_words": total_words,
            "overall_ai_percent": round(weighted * 100, 1),
            "flagged_words_percent": round(flagged_pct * 100, 1),
            "threshold": args.threshold,
            "chunks": [asdict(r) for r in results], "disclaimer": DISCLAIMER,
        }, indent=2))
        return 0

    print(" " * 60, end="\r", file=sys.stderr)
    print(f"\nFile:     {args.file.name}")
    print(f"Backend:  {backend.name}" + (f" ({args.model})" if backend.name == "local" else ""))
    print(f"Words:    {total_words} in {len(results)} chunk(s)\n")
    print(f"{'#':>3}  {'words':>5}  {'AI %':>6}  flag  preview")
    print("-" * 78)
    for r in results:
        flag = " AI " if r.ai_prob >= args.threshold else "    "
        print(f"{r.index:>3}  {r.words:>5}  {r.ai_prob * 100:>5.1f}%  {flag}  {r.preview}...")
    print("-" * 78)
    print(f"Overall AI estimate (word-weighted mean P(AI)):   {weighted * 100:5.1f}%")
    print(f"Share of words in chunks flagged >= {args.threshold:.0%}:          {flagged_pct * 100:5.1f}%")
    print("\n" + DISCLAIMER)
    return 0


if __name__ == "__main__":
    sys.exit(main())
