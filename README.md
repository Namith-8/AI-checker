# AI Writing Checker

**[▶ Live demo: ai-checker-docs.streamlit.app](https://ai-checker-docs.streamlit.app/)**

A Turnitin-style detector for AI-generated writing that runs entirely on your own machine.
Upload an essay (PDF, DOCX or TXT) or paste text. You get an overall AI score and a highlighted
report that shows which sentences read as AI-generated.

**Highlights**
- **Sentence-level detection, modeled on Turnitin's published method.** Only long-form prose
  is scored. Overlapping windows give each sentence a probability, and the score is the share
  of prose that is flagged.
- **A modern academic-writing detector.** It uses a DeBERTa-v3-large classifier fine-tuned on
  academic text.
- **Measured, not guessed.** Out of the box, the model wrongly flagged **62% of human texts** at
  its default cut-off. It is re-calibrated on about 2,000 labelled texts from 2026 benchmarks,
  including Claude, GPT-5.2 and Gemini 3 output, and checked with 5-fold cross-validation.
- **Private by design.** Documents never leave the machine, and no API keys are needed.

---

## How it works

```mermaid
flowchart LR
    A[PDF / DOCX / TXT] --> B[Extract paragraphs<br/>with structure]
    B --> C[Keep qualifying prose<br/>drop title page, headings,<br/>tables, lists, references]
    C --> D[Split into sentences<br/>citation-aware]
    D --> E[Overlapping ~150-word windows]
    E --> F[DeBERTa-v3 classifier]
    F --> G[Calibrated<br/>P AI per window]
    G --> H[Average windows<br/>per sentence]
    H --> I[Flag sentences ≥ threshold<br/>score = % of prose flagged]
```

| Step | What it does | Why |
|---|---|---|
| Qualifying text | Excludes headings, title pages, tables, lists, captions and the reference list | Turnitin scores only long-form prose, and non-prose distorts detectors |
| Sentence splitting | Handles citations and abbreviations such as `(Pascoe et al., 2024, p. 3)`, `e.g.`, `Dr.` | Naive splitting breaks academic sentences apart |
| Sliding windows | Scores windows of about 150 words, starting every 4 sentences | Gives each sentence context, and mixed human/AI documents are localized |
| Calibration | Re-maps the model's raw output with constants fitted on labelled 2026 data | The raw model is badly over-confident on formal human writing |
| Reporting | Shows 1–19% as `*%` and requires 300+ words, as Turnitin does | Low scores and short texts are where false positives concentrate |

### Detectors
The app has two modes. Both are re-calibrated with the same method.

- **Fast (default):** [fakespot-ai/roberta-base-ai-text-detection-v1](https://huggingface.co/fakespot-ai/roberta-base-ai-text-detection-v1),
  a RoBERTa-base model with 125M parameters. It checks a 2,000-word essay in about 20 seconds
  on 2 CPU cores.
- **Thorough:** [desklib/ai-text-detector-academic-v1.01](https://huggingface.co/desklib/ai-text-detector-academic-v1.01),
  a DeBERTa-v3-large model fine-tuned on academic writing. The general-domain version of this
  model leads the [RAID benchmark](https://raid-bench.xyz/leaderboard). It is about 5× slower,
  and more accurate on borderline text.

I also tested *Binoculars* (Hans et al., 2024), a zero-shot perplexity method, using small
Qwen2.5-0.5B models. On CPU it took about 7.7 s per passage, and in a small sample it showed
no clear separation between human and AI text, so it was left out.

---

## Results

These numbers are out-of-sample (5-fold cross-validation) on 2,001 labelled passages of about
170 words each, from [coai/ai-text-detection-benchmark](https://huggingface.co/datasets/coai/ai-text-detection-benchmark)
and [textsightai/ai-text-detection-benchmark-2026](https://huggingface.co/datasets/textsightai/ai-text-detection-benchmark-2026).

| | Human text wrongly flagged | AI text detected |
|---|---|---|
| Thorough model, raw, at its default 0.5 cut-off | **62.1%** | 99.4% |
| **Thorough, calibrated, at threshold 0.85** | **2.2%** | **52.2%** |
| **Fast, calibrated, at threshold 0.80** | **1.0%** | **33.6%** |

AUROC is 0.946 for Thorough and 0.859 for Fast. At a matched 1% false-positive rate, the two
detect almost the same share of AI text (35.5% vs 33.8%), so Fast is the default.
False positives for the Thorough model, by type of human writing, at the 0.85 threshold:

| Human writing | Wrongly flagged |
|---|---|
| Wikipedia (pre-2022) | 0.0% |
| Published literature | 0.0% |
| PubMed papers by non-native English authors | 0.0% |
| arXiv abstracts (very formulaic) | 4.5% |

The threshold deliberately favours avoiding false accusations over catching every AI passage,
which is the same trade-off Turnitin makes. The AI test set is hard: about 600 of its passages
are AI *paraphrases of real human abstracts*. Detection varies by model, from 92% for Claude
Haiku 4.5 to near 0% for Claude Opus 5 (12 samples). Within a full document, each sentence is
averaged over several overlapping windows, which steadies the result.

---

## Quick start

```bash
cd Turnitin
pip install -r requirements.txt

# Web app
python -m streamlit run web_app.py

# Command line
python ai_check.py essay.docx                    # score + flagged sentences
python ai_check.py essay.docx --html report.html # highlighted report
python ai_check.py essay.docx --json             # machine-readable output

# Tests
python -m unittest test_ai_check
```

The first run downloads the model (0.5 GB for Fast, 1.7 GB for Thorough). A 2,000-word essay
takes about 20 seconds in Fast mode, or add `--thorough` for the larger model. On an NVIDIA GPU, install the CUDA build of PyTorch
for a 10–20× speed-up.

To re-measure accuracy or refit the calibration: `python calibrate.py --baseline`.

---

## Project structure

```
Turnitin/            ← main application
  ai_check.py        detection engine + CLI (extraction, segmentation, detectors, scoring)
  web_app.py         Streamlit interface (upload / paste, live threshold, downloads)
  report_html.py     Turnitin-style highlighted HTML report
  calibrate.py       benchmark download, evaluation and calibration
  test_ai_check.py   unit tests (run without downloading models)
  Dockerfile         container image (e.g. Hugging Face Spaces)
  DEPLOY.md          deployment guide
AI_detector/         earlier prototype (single RoBERTa model, paragraph-level)
1_tester_Aichecker.py  first command-line experiment
```

The repository shows the project's progression: a single-model command-line script, then a
paragraph-level web app, then the current calibrated, sentence-level detector.

## Tech stack
Python · PyTorch · Hugging Face Transformers · Streamlit · NumPy · python-docx · pypdf · Docker

---

## Limitations and responsible use
No AI detector is proof of authorship, and that includes Turnitin. This tool can be wrong.
It is less reliable on short texts, formulaic writing (abstracts, lab reports), heavily edited
AI text and some non-native-English writing. Its scores are not identical to Turnitin's,
because Turnitin's model is proprietary. Use the results as a starting point for a
conversation, never as the sole basis for an academic decision.

## Author
**Namith Chandrashekar**
