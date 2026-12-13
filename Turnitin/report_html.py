"""report_html.py - render a Report as a self-contained, Turnitin-style HTML page."""
from __future__ import annotations

import html
from datetime import datetime

from ai_check import DISCLAIMER, LOW_SCORE_CUTOFF, MIN_QUALIFYING_WORDS, Report

_CSS = """
:root { --ai:#00b8d9; --ai-bg:#d9f6fc; --ink:#1d2433; --muted:#667085; --line:#e4e7ec; }
* { box-sizing:border-box; }
body { margin:0; font:15px/1.6 "Segoe UI", system-ui, -apple-system, sans-serif; color:var(--ink); background:#f5f6f8; }
.wrap { max-width:960px; margin:0 auto; padding:24px; }
.card { background:#fff; border:1px solid var(--line); border-radius:10px; padding:24px 28px; margin-bottom:18px; }
.top { display:flex; gap:28px; align-items:center; flex-wrap:wrap; }
.score { font-size:56px; font-weight:700; line-height:1; color:var(--ai); min-width:140px; }
.score.na { color:var(--muted); }
.score small { display:block; font-size:13px; font-weight:500; color:var(--muted); margin-top:8px; letter-spacing:.02em; }
.meta { color:var(--muted); font-size:13px; }
.meta b { color:var(--ink); font-weight:600; }
h1 { font-size:20px; margin:0 0 4px; }
h2 { font-size:15px; margin:0 0 12px; text-transform:uppercase; letter-spacing:.06em; color:var(--muted); }
.bar { height:10px; background:#eef0f3; border-radius:6px; overflow:hidden; margin:14px 0 6px; }
.bar > div { height:100%; background:var(--ai); }
.legend { display:flex; gap:18px; font-size:13px; color:var(--muted); flex-wrap:wrap; }
.sw { display:inline-block; width:12px; height:12px; border-radius:3px; vertical-align:-1px; margin-right:6px; }
.warn { background:#fff8e6; border:1px solid #f5d48a; border-radius:8px; padding:10px 14px; font-size:13px; margin-top:12px; }
.doc p { margin:0 0 14px; }
.doc .ex { color:#98a2b3; }
.doc .hd { font-weight:600; color:#475467; }
.s { border-radius:3px; padding:1px 0; }
.s.ai { background:var(--ai-bg); box-shadow: inset 0 -2px 0 var(--ai); cursor:help; }
.s.mid { background:linear-gradient(transparent 70%, #e7f9fd 70%); cursor:help; }
.foot { font-size:12px; color:var(--muted); }
details { font-size:13px; color:var(--muted); }
"""


def _score_class(report: Report) -> str:
    return "score na" if report.display_score in ("--", "*%") else "score"


def render_html(report: Report, title: str | None = None) -> str:
    e = html.escape
    pct = report.ai_percent if report.qualifying_words >= MIN_QUALIFYING_WORDS else 0
    head_note = {
        "--": f"Not scored: fewer than {MIN_QUALIFYING_WORDS} qualifying words",
        "*%": f"Below {LOW_SCORE_CUTOFF}%: low-confidence range, not shown as a number",
    }.get(report.display_score, "of qualifying text detected as likely AI-generated")

    # Document body, sentence by sentence.
    body: list[str] = []
    by_para: dict[int, list] = {}
    for s in report.sentences:
        by_para.setdefault(s.paragraph, []).append(s)
    for pi, para in enumerate(report.paragraphs):
        sents = by_para.get(pi, [])
        if para.kind != "body":
            cls = "hd" if para.kind == "heading" else "ex"
            body.append(f'<p class="{cls}" title="Excluded: {e(para.kind)}">{e(para.text)}</p>')
            continue
        spans = []
        for s in sents:
            if s.ai_prob is None:
                spans.append(e(s.text))
                continue
            tip = f"P(AI) {s.ai_prob * 100:.0f}%"
            cls = "s ai" if s.flagged else ("s mid" if s.ai_prob >= report.threshold * 0.8 else "s")
            spans.append(f'<span class="{cls}" title="{tip}">{e(s.text)}</span>')
        body.append("<p>" + " ".join(spans) + "</p>")

    warnings = "".join(f'<div class="warn">{e(w)}</div>' for w in report.warnings)
    flagged_sent = sum(1 for s in report.sentences if s.flagged)
    scored_sent = sum(1 for s in report.sentences if s.ai_prob is not None)

    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{e(title or "AI writing report - " + report.source)}</title>
<style>{_CSS}</style></head>
<body><div class="wrap">
<div class="card">
  <h1>AI writing report</h1>
  <div class="meta"><b>{e(report.source)}</b> &middot; generated {datetime.now():%d %b %Y, %H:%M}</div>
</div>
<div class="card">
  <div class="top">
    <div class="{_score_class(report)}">{e(report.display_score)}<small>AI WRITING</small></div>
    <div style="flex:1;min-width:260px">
      <div>{e(head_note)}</div>
      <div class="bar"><div style="width:{pct:.1f}%"></div></div>
      <div class="meta"><b>{report.flagged_words}</b> of <b>{report.qualifying_words}</b> qualifying words flagged
        &middot; {flagged_sent} of {scored_sent} sentences
        &middot; exact {report.ai_percent:.1f}%</div>
    </div>
  </div>
  {warnings}
</div>
<div class="card">
  <h2>Document</h2>
  <div class="legend">
    <span><span class="sw" style="background:var(--ai-bg);box-shadow:inset 0 -2px 0 var(--ai)"></span>Likely AI-generated</span>
    <span><span class="sw" style="background:#e7f9fd"></span>Borderline (not counted)</span>
    <span><span class="sw" style="background:#eef0f3"></span><span style="color:#98a2b3">Grey text</span> = excluded, not prose</span>
  </div>
  <p class="meta" style="margin-top:8px">Hover over any sentence to see its probability.</p>
  <div class="doc">{''.join(body)}</div>
</div>
<div class="card foot">
  <details><summary>How this score is calculated</summary>
  <p>Only qualifying text (long-form prose) is checked; title pages, headings, lists, tables and the reference list are excluded.
  The prose is scored in overlapping windows of about 150 words by a DeBERTa-v3 classifier trained on academic writing,
  combined with the zero-shot Binoculars perplexity test. Each sentence gets the average probability of the windows that cover it,
  and is flagged at {report.threshold:.0%} or above. The score is the share of qualifying words in flagged sentences.
  As in Turnitin, scores of 1-{LOW_SCORE_CUTOFF - 1}% are shown as *% because false positives are most likely there.</p></details>
  <p>{e(DISCLAIMER)}</p>
</div>
</div></body></html>"""
