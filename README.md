# AI Writing Checker

A Turnitin-style detector for AI-generated writing that runs entirely on your own machine.
Upload an essay (PDF, DOCX or TXT) or paste text. You get an overall AI score and a highlighted
report that shows which sentences read as AI-generated.

**Highlights**
- **Sentence-level detection, modeled on Turnitin's published method.** Only long-form prose
  is scored. Overlapping windows give each sentence a probability, and the score is the share
  of prose that is flagged.
- **Two complementary detectors.** A DeBERTa-v3-large classifier fine-tuned on academic writing
  is combined with *Binoculars*, a zero-shot perplexity test. The two are joined by a calibrated
  logistic ensemble.
- **Measured, not guessed.** The weights and threshold are fitted on about 2,000 labelled texts
  from 2026 benchmarks, including Claude, GPT-5.2 and Gemini 3 output, and checked with 5-fold
  cross-validation.
- **Private by design.** Documents never leave the machine, and no API keys are needed.

---

## How it works

```mermaid
flowchart LR
    A[PDF / DOCX / TXT] --> B[Extract paragraphs<br/>with structure]
    B --> C[Keep qualifying prose<br/>drop title page, headings,<br/>tables, lists, references]
    C --> D[Split into sentences<br/>citation-aware]
    D --> E[Overlapping ~150-word windows]
    E --> F1[DeBERTa-v3 classifier]
    E --> F2[Binoculars<br/>Qwen2.5 observer/performer]
    F1 --> G[Calibrated ensemble<br/>P AI per window]
    F2 --> G
    G --> H[Average windows<br/>per sentence]
    H --> I[Flag sentences ≥ threshold<br/>score = % of prose flagged]
```

| Step | What it does | Why |
|---|---|---|
| Qualifying text | Excludes headings, title pages, tables, lists, captions and the reference list | Turnitin scores only long-form prose, and non-prose distorts detectors |
| Sentence splitting | Handles citations and abbreviations such as `(Pascoe et al., 2024, p. 3)`, `e.g.`, `Dr.` | Naive splitting breaks academic sentences apart |
| Sliding windows | Scores windows of about 150 words, starting every 2 sentences | Gives each sentence context, and mixed human/AI documents are localized |
| Ensemble | Combines a supervised classifier with a zero-shot perplexity test | The classifier is accurate on known models; Binoculars generalizes to new ones |
| Reporting | Shows 1–19% as `*%` and requires 300+ words, as Turnitin does | Low scores and short texts are where false positives concentrate |

### Detectors
- **[desklib/ai-text-detector-academic-v1.01](https://huggingface.co/desklib/ai-text-detector-academic-v1.01)**:
  DeBERTa-v3-large with mean pooling, fine-tuned on academic writing. The general-domain
  version of this model leads the [RAID benchmark](https://raid-bench.xyz/leaderboard).
- **[Binoculars](https://arxiv.org/abs/2401.12070)** (Hans et al., ICML 2024): the ratio of
  a text's perplexity to the cross-perplexity between two related language models
  (Qwen2.5-0.5B and Qwen2.5-0.5B-Instruct). It needs no training data, which makes it robust
  to AI models released after the classifier was trained.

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

The first run downloads the models (about 3.5 GB). On machines with less than 6 GB of RAM,
the app automatically switches to a lighter classifier-only mode, which has its own calibrated
threshold. On an NVIDIA GPU, install the CUDA build of PyTorch for a 10–20× speed-up.

To re-measure accuracy or refit the ensemble: `python calibrate.py --baseline`.

---

## Project structure

```
Turnitin/            ← main application
  ai_check.py        detection engine + CLI (extraction, segmentation, detectors, scoring)
  web_app.py         Streamlit interface (upload / paste, live threshold, downloads)
  report_html.py     Turnitin-style highlighted HTML report
  calibrate.py       benchmark download, evaluation and ensemble fitting
  test_ai_check.py   unit tests (run without downloading models)
  Dockerfile         Hugging Face Spaces deployment (full ensemble)
  DEPLOY.md          deployment guide
AI_detector/         earlier prototype (single RoBERTa model, paragraph-level)
1_tester_Aichecker.py  first command-line experiment
```

The repository shows the project's progression: a single-model command-line script, then a
paragraph-level web app, then the current calibrated, sentence-level ensemble.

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
