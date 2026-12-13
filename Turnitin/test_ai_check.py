import unittest
from io import BytesIO

from docx import Document
from pypdf import PdfWriter

from ai_check import (
    Paragraph,
    Report,
    analyze_paragraphs,
    build_sentences,
    build_windows,
    classify_paragraphs,
    extract_uploaded_paragraphs,
    extract_uploaded_text,
    split_sentences,
)
from report_html import render_html

HUMAN = ("I walked to the shop on Tuesday because the bus was late again and my sister needed milk. "
         "The cashier, who I have known for years, told me the price had gone up twice this month. ")
AI = ("Furthermore, it is essential to recognize that effective communication fosters collaboration. "
      "Moreover, organizations that prioritize transparency cultivate trust among stakeholders. ")


class KeywordDetector:
    """Fake detector: P(AI) = share of AI marker words in the window."""

    def probabilities(self, texts, progress=None):
        out = []
        for t in texts:
            ai = t.count("Furthermore") + t.count("Moreover")
            hu = t.count("walked") + t.count("cashier")
            out.append(ai / max(1, ai + hu))
        return out


class ExtractionTests(unittest.TestCase):
    def test_txt_upload(self):
        self.assertEqual(extract_uploaded_text("notes.txt", b"First line.\n\nSecond line."),
                         "First line.\n\nSecond line.")

    def test_docx_keeps_heading_and_table_kinds(self):
        d = Document()
        d.add_heading("Introduction", level=1)
        d.add_paragraph("A paragraph from an uploaded document that is long enough to be prose.")
        d.add_table(rows=1, cols=2).rows[0].cells[0].text = "cell"
        buf = BytesIO()
        d.save(buf)
        paras = extract_uploaded_paragraphs("r.docx", buf.getvalue())
        self.assertEqual([p.kind for p in paras], ["heading", "body", "table"])

    def test_blank_pdf_has_no_text(self):
        pdf = PdfWriter()
        pdf.add_blank_page(width=100, height=100)
        buf = BytesIO()
        pdf.write(buf)
        self.assertEqual(extract_uploaded_text("scan.pdf", buf.getvalue()), "")

    def test_rejects_unsupported_type(self):
        with self.assertRaisesRegex(ValueError, "Unsupported file type"):
            extract_uploaded_text("report.rtf", b"content")


class SegmentationTests(unittest.TestCase):
    def test_citations_and_abbreviations_do_not_split(self):
        s = split_sentences("Risk is uncertain (Pascoe et al., 2024, p. 3). It matters, e.g. for Dr. Smith. Done!")
        self.assertEqual(s, ["Risk is uncertain (Pascoe et al., 2024, p. 3).",
                             "It matters, e.g. for Dr. Smith.", "Done!"])

    def test_references_and_title_page_are_excluded(self):
        paras = classify_paragraphs([
            Paragraph("My Essay Title"),
            Paragraph("Jane Doe"),
            Paragraph(HUMAN * 2),
            Paragraph("References"),
            Paragraph("Pascoe, A. (2024). A long reference entry about risk management in projects. Journal, 3(1), 1-10."),
        ])
        self.assertEqual([p.kind for p in paras], ["heading", "heading", "body", "heading", "reference"])

    def test_every_qualifying_sentence_is_covered_by_a_window(self):
        sents = build_sentences([Paragraph((HUMAN + AI) * 10)])
        covered = {i for w in build_windows(sents) for i in w}
        self.assertEqual(covered, {i for i, s in enumerate(sents) if s.qualifying})


class AnalysisTests(unittest.TestCase):
    def test_mixed_document_flags_only_the_ai_part(self):
        paras = [Paragraph(HUMAN * 6), Paragraph(AI * 6)]
        r = analyze_paragraphs(paras, KeywordDetector(), threshold=0.5)
        human_flags = [s.flagged for s in r.sentences if s.paragraph == 0]
        ai_flags = [s.flagged for s in r.sentences if s.paragraph == 1]
        self.assertLess(sum(human_flags), 3)          # at most the boundary sentences blur
        self.assertGreater(sum(ai_flags), len(ai_flags) - 3)
        self.assertTrue(30 < r.ai_percent < 70)

    def test_display_score_follows_turnitin_rules(self):
        def rep(words, pct):
            return Report("x", [], [], words, 0, pct, 0, 0, 0.5, 0)
        self.assertEqual(rep(200, 80).display_score, "--")
        self.assertEqual(rep(500, 0).display_score, "0%")
        self.assertEqual(rep(500, 12).display_score, "*%")
        self.assertEqual(rep(500, 45.4).display_score, "45%")

    def test_html_report_escapes_text(self):
        r = analyze_paragraphs([Paragraph("<script>alert(1)</script> " + HUMAN * 3)], KeywordDetector())
        page = render_html(r)
        self.assertNotIn("<script>alert", page)
        self.assertIn("&lt;script&gt;", page)


if __name__ == "__main__":
    unittest.main()
