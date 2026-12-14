"""ai_check.py - Turnitin-style AI writing detection, run locally.

How it works (modelled on Turnitin's published description of its AI checker):

1. Extract the document, keeping paragraph structure.
2. Keep only *qualifying text*: long-form prose. Title pages, headings, lists,
   tables, captions and the reference list are excluded, as Turnitin does.
3. Split the prose into sentences and score overlapping windows of a few
   sentences each (~150 words), so every sentence is judged in context.
4. Each sentence's AI probability is the average of the windows that cover it.
   A sentence is flagged when that probability reaches the threshold.
5. The document score is the share of qualifying words in flagged sentences.
   Like Turnitin, scores of 1-19% are shown as "*%" (low-confidence zone) and
   documents under 300 qualifying words get no reliable score.

Detector: desklib/ai-text-detector-academic-v1.01, a DeBERTa-v3-large classifier
fine-tuned for academic writing, with its output re-calibrated on 2026 benchmark
data (Claude, GPT-5.2, Gemini 3 and other modern models; see calibrate.py).

Usage:
    python ai_check.py essay.docx
    python ai_check.py essay.docx --html report.html
    python ai_check.py paper.pdf --json
    python -m streamlit run web_app.py

The result is an ESTIMATE. No AI detector, Turnitin's included, is proof of
authorship, and this tool's number will not match Turnitin's exactly.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
import time
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from typing import Callable, Iterable, Protocol, Sequence

DISCLAIMER = (
    "This is an estimate from automated detectors, not proof. AI detectors, "
    "Turnitin's included, make mistakes - especially on short, formulaic, heavily "
    "edited or non-native-English writing. Use it as a starting point for a "
    "conversation, never as the sole basis for an academic decision."
)

# ----------------------------------------------------------------------------
# Tunables (calibrated with calibrate.py; see README section in that file)
# ----------------------------------------------------------------------------
MIN_QUALIFYING_WORDS = 300      # Turnitin will not score documents below this
LOW_SCORE_CUTOFF = 20           # Turnitin shows 1-19% as "*%"
WINDOW_WORDS = 150              # target words per scoring window
WINDOW_MAX_SENTENCES = 12
WINDOW_STRIDE = 4               # a new window starts every N sentences (~2 windows per sentence)
SENTENCE_THRESHOLD = 0.85       # "thorough" mode: flag a sentence when calibrated P(AI) >= this

CLASSIFIER_MODEL = "desklib/ai-text-detector-academic-v1.01"

# Calibration of the classifier logit, fitted by calibrate.py on ~2,000 labelled
# 2026 benchmark texts (5-fold cross-validated).
CALIB_B0 = -4.6090
CALIB_B1 = 0.6841

# Default "fast" mode: RoBERTa-base detector, ~5x faster, same calibration method.
# At 0.80: 1.0% of human passages flagged, 33.6% of AI passages detected (5-fold CV).
FAST_MODEL = "fakespot-ai/roberta-base-ai-text-detection-v1"
FAST_B0 = -1.0945
FAST_B1 = 0.4052
FAST_THRESHOLD = 0.80


# ============================================================================
# 1. Extraction: paragraphs with a "kind" so non-prose can be excluded
# ============================================================================
@dataclass
class Paragraph:
    text: str
    kind: str = "body"      # body | heading | list | table | caption | reference | short


_HEADING_STYLE = re.compile(r"^(heading|title|subtitle|toc|caption)", re.I)
_LIST_STYLE = re.compile(r"list", re.I)
_REFERENCES_HEADING = re.compile(
    r"^\s*(references?( list)?|bibliography|works cited|literature cited|sources|"
    r"citations|reference list|works consulted)\s*:?\s*$",
    re.I,
)
_APPENDIX_HEADING = re.compile(r"^\s*(appendix|appendices)\b", re.I)
_BULLET = re.compile(r"^\s*([-*•▪●–◦]|\(?\d{1,2}[.)]|\(?[a-z][.)])\s+")


def _docx_paragraphs(source) -> list[Paragraph]:
    import docx  # python-docx
    from docx.table import Table
    from docx.text.paragraph import Paragraph as DocxParagraph

    document = docx.Document(source)
    out: list[Paragraph] = []
    # Walk the body in document order so tables stay where they appear.
    for child in document.element.body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            p = DocxParagraph(child, document)
            text = p.text.strip()
            if not text:
                continue
            style = (p.style.name if p.style is not None else "") or ""
            is_numbered = child.find(".//{*}numPr") is not None
            if _HEADING_STYLE.match(style):
                kind = "heading"
            elif _LIST_STYLE.search(style) or is_numbered:
                kind = "list"
            else:
                kind = "body"
            out.append(Paragraph(text, kind))
        elif tag == "tbl":
            table = Table(child, document)
            for row in table.rows:
                cells = [c.text.strip() for c in row.cells if c.text.strip()]
                if cells:
                    out.append(Paragraph(" | ".join(dict.fromkeys(cells)), "table"))
    return out


def _pdf_paragraphs(source) -> list[Paragraph]:
    from pypdf import PdfReader

    reader = PdfReader(source)
    pages = [(page.extract_text() or "") for page in reader.pages]

    # Drop running headers/footers: short lines repeated on many pages.
    line_counts: dict[str, int] = {}
    for text in pages:
        for line in {l.strip() for l in text.splitlines() if l.strip()}:
            key = re.sub(r"\d+", "#", line)
            line_counts[key] = line_counts.get(key, 0) + 1
    repeated = {k for k, n in line_counts.items() if len(pages) >= 3 and n >= max(3, len(pages) // 2)}

    lines: list[str] = []
    for text in pages:
        for line in text.splitlines():
            s = line.strip()
            if not s or re.fullmatch(r"(page\s*)?\d+(\s*of\s*\d+)?", s, re.I):
                continue
            if len(s) < 80 and re.sub(r"\d+", "#", s) in repeated:
                continue
            lines.append(s)
        lines.append("")  # page break is a soft paragraph boundary

    widths = [len(l) for l in lines if len(l) > 20]
    full = statistics.median(widths) if widths else 80

    paragraphs: list[str] = []
    buf = ""
    for line in lines:
        if not line:
            continue
        starts_new = (
            not buf
            or _BULLET.match(line) is not None
            or (re.search(r"[.!?:][\"')\]]?$", buf) and len(prev) < 0.85 * full)
            or (len(prev) < 0.6 * full and not re.search(r"[,;\-]$", prev))
        )
        if starts_new and buf:
            paragraphs.append(buf)
            buf = ""
        if buf.endswith("-") and line[:1].islower():
            buf = buf[:-1] + line           # de-hyphenate across line breaks
        else:
            buf = f"{buf} {line}".strip()
        prev = line
    if buf:
        paragraphs.append(buf)
    return [Paragraph(p, "list" if _BULLET.match(p) else "body") for p in paragraphs]


def _txt_paragraphs(text: str) -> list[Paragraph]:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    blocks = re.split(r"\n\s*\n", text)
    if len(blocks) == 1:                    # no blank lines: one paragraph per line
        blocks = text.split("\n")
    out = []
    for b in blocks:
        b = " ".join(l.strip() for l in b.splitlines() if l.strip())
        if b:
            out.append(Paragraph(b, "list" if _BULLET.match(b) else "body"))
    return out


def _decode(raw: bytes) -> str:
    for enc in ("utf-8-sig", "utf-16") if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else ("utf-8-sig",):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            pass
    return raw.decode("cp1252", errors="replace")


def _paragraphs_from(ext: str, source: Path | BytesIO) -> list[Paragraph]:
    if ext == ".txt" or ext == ".md":
        raw = source.read_bytes() if isinstance(source, Path) else source.read()
        return _txt_paragraphs(_decode(raw))
    if ext == ".pdf":
        return _pdf_paragraphs(str(source) if isinstance(source, Path) else source)
    if ext == ".docx":
        return _docx_paragraphs(str(source) if isinstance(source, Path) else source)
    raise ValueError(f"Unsupported file type '{ext}'. Use .pdf, .docx or .txt")


def extract_paragraphs(path: Path) -> list[Paragraph]:
    return _paragraphs_from(path.suffix.lower(), path)


def extract_uploaded_paragraphs(filename: str, content: bytes) -> list[Paragraph]:
    return _paragraphs_from(Path(filename).suffix.lower(), BytesIO(content))


def extract_text(path: Path) -> str:
    return "\n\n".join(p.text for p in extract_paragraphs(path))


def extract_uploaded_text(filename: str, content: bytes) -> str:
    return "\n\n".join(p.text for p in extract_uploaded_paragraphs(filename, content))


# ============================================================================
# 2. Qualifying text + sentence segmentation
# ============================================================================
_ABBREVIATIONS = {
    "al", "e.g", "i.e", "etc", "vs", "cf", "p", "pp", "fig", "figs", "no", "nos",
    "vol", "vols", "dr", "mr", "mrs", "ms", "prof", "inc", "ltd", "co", "corp", "jr",
    "sr", "st", "u.s", "u.k", "u.n", "e.u", "approx", "ed", "eds", "ch", "sec", "eq",
    "ref", "refs", "dept", "est", "jan", "feb", "mar", "apr", "jun", "jul", "aug",
    "sep", "sept", "oct", "nov", "dec", "mt", "ave", "a.m", "p.m", "ph.d", "viz",
}
_SENT_END = re.compile(r"[.!?]+[\"'”’)\]]*\s+(?=[\"'“‘(\[]?[A-Z0-9])")


def split_sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    sentences, start = [], 0
    for m in _SENT_END.finditer(text):
        before = text[start:m.start() + 1]
        last = re.search(r"([A-Za-z][A-Za-z.]*)\.$", before.rstrip("\"'”’)]"))
        if last:
            word = last.group(1).lower().rstrip(".")
            if word in _ABBREVIATIONS or (len(word) == 1 and word.isalpha()):
                continue                    # "et al." / "p." / initials: not an end
        sentences.append(text[start:m.end()].strip())
        start = m.end()
    tail = text[start:].strip()
    if tail:
        sentences.append(tail)
    return sentences


def _word_count(text: str) -> int:
    return len(re.findall(r"\b[\w'’-]+\b", text))


def classify_paragraphs(paragraphs: Sequence[Paragraph]) -> list[Paragraph]:
    """Mark everything that is not long-form prose, as Turnitin does."""
    out: list[Paragraph] = []
    in_references = False
    for p in paragraphs:
        text, kind = p.text.strip(), p.kind
        words = _word_count(text)
        if _REFERENCES_HEADING.match(text):
            in_references = True
            out.append(Paragraph(text, "heading"))
            continue
        if in_references and _APPENDIX_HEADING.match(text):
            in_references = False
        if in_references:
            kind = "reference"
        elif kind == "body":
            ends_like_prose = re.search(r"[.!?:;][\"'”’)\]]*$", text) is not None
            if words < 12 and not ends_like_prose:
                kind = "heading" if words <= 15 else "short"
            elif words < 8:
                kind = "short"
            elif _BULLET.match(text) and words < 60:
                kind = "list"
        out.append(Paragraph(text, kind))
    return out


# ============================================================================
# 3. Detectors - each maps a batch of texts to raw scores
# ============================================================================
def _pick_device(torch):
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _model_path(name: str) -> str:
    """Resolve a Hugging Face model id to a local directory (downloads once)."""
    p = Path(name)
    if p.is_dir():
        return str(p)
    from huggingface_hub import snapshot_download

    return snapshot_download(name, allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt"])


def _memory_limit_gb() -> float | None:
    """RAM available to this process: the container limit if any, else physical RAM."""
    for f in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            raw = Path(f).read_text().strip()
            if raw.isdigit() and int(raw) < 1 << 50:
                return int(raw) / 2**30
        except OSError:
            pass
    try:
        import psutil

        return psutil.virtual_memory().total / 2**30
    except ImportError:
        pass
    try:
        import os

        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    except (AttributeError, ValueError, OSError):
        return None


def _low_memory() -> bool:
    gb = _memory_limit_gb()
    return gb is not None and gb < 6.0


def _read_safetensors(path: Path, dtype) -> dict:
    """Read a .safetensors file one tensor at a time.

    safetensors' own loaders can briefly hold the file twice in memory; this keeps
    the peak at one copy (and converts dtype tensor by tensor).
    """
    import json as _json

    import torch

    dtypes = {"F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16, "I64": torch.int64}
    out = {}
    with open(path, "rb") as f:
        header_len = int.from_bytes(f.read(8), "little")
        header = _json.loads(f.read(header_len))
        base = 8 + header_len
        for name, info in sorted(((k, v) for k, v in header.items() if k != "__metadata__"),
                                 key=lambda kv: kv[1]["data_offsets"][0]):
            start, end = info["data_offsets"]
            src = dtypes[info["dtype"]]
            t = torch.empty(info["shape"], dtype=src)
            f.seek(base + start)
            f.readinto(memoryview(t.view(-1).view(torch.uint8).numpy()) if t.numel() else bytearray())
            assert t.numel() * t.element_size() == end - start
            out[name] = t.to(dtype) if t.is_floating_point() and src != dtype else t
    return out


class DesklibClassifier:
    """DeBERTa-v3-large + mean pooling + linear head (desklib model card)."""

    name = "classifier"

    def __init__(self, model_name: str = CLASSIFIER_MODEL, max_len: int = 320, batch_size: int = 8):
        import torch
        from transformers import AutoConfig, AutoModel, AutoTokenizer

        self.torch = torch
        self.device = _pick_device(torch)
        path = _model_path(model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        config = AutoConfig.from_pretrained(path)
        # Build the network on the "meta" device (no memory), then adopt the file's
        # tensors directly (assign=True). Only one copy of the 1.7 GB of weights ever
        # exists, which keeps peak RAM low enough for Streamlit Community Cloud.
        with torch.device("meta"):
            self.backbone = AutoModel.from_config(config)
            self.head = torch.nn.Linear(config.hidden_size, 1)
        # On small servers store weights as bfloat16: 0.8 GB instead of 1.6 GB. Tested on 64
        # benchmark texts: 100% identical flag decisions, max probability change 0.008.
        dtype = torch.bfloat16 if (self.device.type == "cpu" and _low_memory()) else torch.float32
        state = _read_safetensors(Path(path) / "model.safetensors", dtype)
        self.backbone.load_state_dict(
            {k[len("model."):]: state.pop(k) for k in list(state) if k.startswith("model.")}, assign=True
        )
        self.head.load_state_dict(
            {k[len("classifier."):]: state.pop(k) for k in list(state) if k.startswith("classifier.")}, assign=True
        )
        # Non-persistent buffers (not stored in the file) are still on "meta": rebuild them.
        for module in self.backbone.modules():
            for name, buf in list(module.named_buffers(recurse=False)):
                if buf.is_meta:
                    if name == "position_ids":
                        module.register_buffer(name, torch.arange(buf.shape[-1]).expand(buf.shape), persistent=False)
                    else:
                        raise RuntimeError(f"Unexpected uninitialised buffer {name} in {type(module).__name__}")
        self.backbone.to(self.device).eval()
        self.head.to(self.device).eval()
        if self.device.type == "cuda":
            self.backbone.half()
            self.head.half()
        self.max_len = max_len
        self.batch_size = batch_size

    def logits(self, texts: Sequence[str]) -> list[float]:
        torch = self.torch
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))  # less padding
        out = [0.0] * len(texts)
        with torch.inference_mode():
            for s in range(0, len(order), self.batch_size):
                idx = order[s:s + self.batch_size]
                enc = self.tokenizer([texts[i] for i in idx], padding=True, truncation=True,
                                     max_length=self.max_len, return_tensors="pt").to(self.device)
                hidden = self.backbone(**enc).last_hidden_state
                mask = enc["attention_mask"].unsqueeze(-1).to(hidden.dtype)
                pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
                for i, v in zip(idx, self.head(pooled).float().squeeze(-1).tolist()):
                    out[i] = float(v)
        return out


class Detector(Protocol):
    def probabilities(self, texts: Sequence[str], progress: Callable[[int, int], None] | None = None) -> list[float]: ...


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, x))))


class FastClassifier:
    """fakespot-ai/roberta-base-ai-text-detection-v1: RoBERTa-base (125M), ~5x faster
    than the DeBERTa-large model. Returns logit(AI) - logit(Human)."""

    def __init__(self, model_name: str = FAST_MODEL, max_len: int = 320, batch_size: int = 16):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.device = _pick_device(torch)
        path = _model_path(model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForSequenceClassification.from_pretrained(path).to(self.device).eval()
        labels = {v.lower(): int(k) for k, v in self.model.config.id2label.items()}
        self.ai, self.human = labels["ai"], labels["human"]
        self.max_len = max_len
        self.batch_size = batch_size

    def logits(self, texts: Sequence[str]) -> list[float]:
        torch = self.torch
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        out = [0.0] * len(texts)
        with torch.inference_mode():
            for s in range(0, len(order), self.batch_size):
                idx = order[s:s + self.batch_size]
                enc = self.tokenizer([" ".join(texts[i].split()) for i in idx], padding=True, truncation=True,
                                     max_length=self.max_len, return_tensors="pt").to(self.device)
                z = self.model(**enc).logits.float()
                for i, v in zip(idx, (z[:, self.ai] - z[:, self.human]).tolist()):
                    out[i] = float(v)
        return out


# mode -> (classifier class, calibration B0, B1, sentence threshold)
MODES = {
    "fast": (FastClassifier, FAST_B0, FAST_B1, FAST_THRESHOLD),
    "thorough": (DesklibClassifier, CALIB_B0, CALIB_B1, SENTENCE_THRESHOLD),
}


class CalibratedDetector:
    """A classifier with a calibrated probability: P(AI) = sigmoid(B0 + B1 * logit).

    Raw detector outputs are badly over-confident on formal human writing (the
    DeBERTa model flagged 62% of human arXiv/Wikipedia/PubMed texts at its own 0.5
    cut-off), so each logit is re-mapped with constants fitted by calibrate.py.
    """

    def __init__(self, mode: str = "fast"):
        cls, self.b0, self.b1, self.threshold = MODES[mode]
        self.mode = mode
        self.classifier = cls()

    def probabilities(self, texts: Sequence[str], progress: Callable[[int, int], None] | None = None,
                      chunk: int = 16) -> list[float]:
        probs: list[float] = []
        for s in range(0, len(texts), chunk):
            logits = self.classifier.logits(list(texts[s:s + chunk]))
            probs += [_sigmoid(self.b0 + self.b1 * z) for z in logits]
            if progress:
                progress(min(s + chunk, len(texts)), len(texts))
        return probs


@lru_cache(maxsize=2)
def load_detector(mode: str = "fast") -> CalibratedDetector:
    return CalibratedDetector(mode)


# ============================================================================
# 4. Sliding windows -> sentence scores -> document score
# ============================================================================
@dataclass
class Sentence:
    text: str
    paragraph: int
    words: int
    qualifying: bool
    ai_prob: float | None = None
    flagged: bool = False


@dataclass
class Report:
    source: str
    paragraphs: list[Paragraph]
    sentences: list[Sentence]
    qualifying_words: int
    flagged_words: int
    ai_percent: float                 # share of qualifying words flagged (0-100)
    mean_prob: float                  # word-weighted mean sentence P(AI) (0-100)
    windows: int
    threshold: float
    seconds: float
    warnings: list[str] = field(default_factory=list)

    @property
    def display_score(self) -> str:
        """Turnitin-style display: '--' (not scored), '0%', '*%' (1-19) or 'NN%'."""
        if self.qualifying_words < MIN_QUALIFYING_WORDS:
            return "--"
        pct = round(self.ai_percent)
        if pct == 0:
            return "0%"
        if pct < LOW_SCORE_CUTOFF:
            return "*%"
        return f"{pct}%"

    def to_dict(self) -> dict:
        return {
            "source": self.source,
            "display_score": self.display_score,
            "ai_percent": round(self.ai_percent, 1),
            "mean_probability": round(self.mean_prob, 1),
            "qualifying_words": self.qualifying_words,
            "flagged_words": self.flagged_words,
            "threshold": self.threshold,
            "windows_scored": self.windows,
            "seconds": round(self.seconds, 1),
            "warnings": self.warnings,
            "sentences": [asdict(s) for s in self.sentences],
            "disclaimer": DISCLAIMER,
        }


def build_sentences(paragraphs: Sequence[Paragraph]) -> list[Sentence]:
    sentences: list[Sentence] = []
    for pi, p in enumerate(paragraphs):
        qualifying = p.kind == "body"
        parts = split_sentences(p.text) if qualifying else [p.text]
        for s in parts:
            sentences.append(Sentence(s, pi, _word_count(s), qualifying))
    return sentences


def build_windows(sentences: Sequence[Sentence], window_words: int = WINDOW_WORDS,
                  stride: int = WINDOW_STRIDE) -> list[list[int]]:
    """Overlapping windows of consecutive qualifying sentences (indices)."""
    q = [i for i, s in enumerate(sentences) if s.qualifying and s.words > 0]
    if not q:
        return []
    windows: list[list[int]] = []
    start = 0
    while start < len(q):
        win, words = [], 0
        j = start
        while j < len(q) and (words < window_words) and len(win) < WINDOW_MAX_SENTENCES:
            win.append(q[j])
            words += sentences[q[j]].words
            j += 1
        windows.append(win)
        if j >= len(q):
            break
        start += stride
    # Make sure the last sentences are covered by a full-size window, too.
    tail, words = [], 0
    for i in reversed(q):
        tail.insert(0, i)
        words += sentences[i].words
        if words >= window_words or len(tail) >= WINDOW_MAX_SENTENCES:
            break
    if tail != windows[-1]:
        windows.append(tail)
    return windows


def analyze_paragraphs(paragraphs: Sequence[Paragraph], detector: Detector, source: str = "",
                       threshold: float | None = None,
                       progress: Callable[[int, int], None] | None = None) -> Report:
    t0 = time.perf_counter()
    if threshold is None:
        threshold = getattr(detector, "threshold", SENTENCE_THRESHOLD)
    paragraphs = classify_paragraphs(paragraphs)
    sentences = build_sentences(paragraphs)
    windows = build_windows(sentences)
    qualifying_words = sum(s.words for s in sentences if s.qualifying)
    warnings: list[str] = []

    if windows:
        texts = [" ".join(sentences[i].text for i in w) for w in windows]
        probs = detector.probabilities(texts, progress=progress)
        acc = [[] for _ in sentences]
        for w, p in zip(windows, probs):
            for i in w:
                acc[i].append(p)
        for s, ps in zip(sentences, acc):
            if s.qualifying and ps:
                s.ai_prob = sum(ps) / len(ps)
                s.flagged = s.ai_prob >= threshold

    flagged_words = sum(s.words for s in sentences if s.flagged)
    scored = [s for s in sentences if s.ai_prob is not None]
    mean_prob = (sum(s.ai_prob * s.words for s in scored) / max(1, sum(s.words for s in scored))) if scored else 0.0
    ai_percent = 100.0 * flagged_words / qualifying_words if qualifying_words else 0.0

    if qualifying_words == 0:
        warnings.append("No qualifying prose was found (scanned PDFs need OCR first).")
    elif qualifying_words < MIN_QUALIFYING_WORDS:
        warnings.append(
            f"Only {qualifying_words} words of qualifying prose. Turnitin needs at least "
            f"{MIN_QUALIFYING_WORDS} to give a score, so treat this result as unreliable."
        )
    excluded = sum(s.words for s in sentences if not s.qualifying)
    if excluded:
        warnings.append(f"{excluded} words were excluded as non-prose (title page, headings, lists, tables, references).")

    return Report(source, list(paragraphs), sentences, qualifying_words, flagged_words, ai_percent,
                  100.0 * mean_prob, len(windows), threshold, time.perf_counter() - t0, warnings)


def analyze_file(path: Path, detector: Detector | None = None, **kw) -> Report:
    return analyze_paragraphs(extract_paragraphs(path), detector or load_detector(), str(path), **kw)


def analyze_text(text: str, detector: Detector | None = None, **kw) -> Report:
    return analyze_paragraphs(_txt_paragraphs(text), detector or load_detector(), "pasted text", **kw)


# ============================================================================
# 5. CLI
# ============================================================================
def _print_report(r: Report, verbose: bool) -> None:
    print(f"\nFile:               {r.source}")
    print(f"Qualifying words:   {r.qualifying_words}   (windows scored: {r.windows}, {r.seconds:.1f}s)")
    print(f"\n  AI WRITING SCORE: {r.display_score}")
    print(f"  (exact: {r.ai_percent:.1f}% of qualifying words flagged; mean P(AI) {r.mean_prob:.1f}%)\n")
    for w in r.warnings:
        print(f"  ! {w}")
    current = -1
    print("\nSentence detail  ([AI] = flagged, [ - ] = excluded):\n" if verbose else "\nFlagged sentences:\n")
    for s in r.sentences:
        if not verbose and not s.flagged:
            continue
        if s.paragraph != current:
            current = s.paragraph
            print()
        tag = "[ - ]" if not s.qualifying else ("[AI] " if s.flagged else "     ")
        prob = f"{s.ai_prob * 100:5.1f}%" if s.ai_prob is not None else "      "
        text = s.text if len(s.text) < 110 else s.text[:107] + "..."
        print(f"{tag} {prob}  {text}")
    print("\n" + DISCLAIMER)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Turnitin-style AI writing detection (local).")
    ap.add_argument("file", type=Path, help="Path to a .pdf, .docx or .txt file")
    ap.add_argument("--threshold", type=float, default=None,
                    help="Flag a sentence when P(AI) >= this (default: the calibrated value)")
    ap.add_argument("--thorough", action="store_true",
                    help="Use the larger DeBERTa model: more accurate, ~5x slower")
    ap.add_argument("--json", action="store_true", help="Print the full result as JSON")
    ap.add_argument("--html", type=Path, help="Also write a highlighted HTML report here")
    ap.add_argument("-v", "--verbose", action="store_true", help="Show every sentence, not only flagged ones")
    args = ap.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):     # Windows consoles choke on e.g. "✓"
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")

    if not args.file.is_file():
        print(f"File not found: {args.file}", file=sys.stderr)
        return 2
    try:
        paragraphs = extract_paragraphs(args.file)
    except (ValueError, OSError) as e:
        print(f"Could not read the file: {e}", file=sys.stderr)
        return 2

    print("Loading the detector (the first run downloads the model)...", file=sys.stderr)
    detector = load_detector("thorough" if args.thorough else "fast")

    def progress(done: int, total: int) -> None:
        if not args.json:
            print(f"  scoring windows {done}/{total}...", end="\r", file=sys.stderr)

    report = analyze_paragraphs(paragraphs, detector, args.file.name, args.threshold, progress)
    print(" " * 50, end="\r", file=sys.stderr)

    if args.html:
        from report_html import render_html

        args.html.write_text(render_html(report), encoding="utf-8")
        print(f"HTML report written to {args.html}", file=sys.stderr)
    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        _print_report(report, args.verbose)
    return 0


if __name__ == "__main__":
    sys.exit(main())
