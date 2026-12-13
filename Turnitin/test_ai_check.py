import unittest
from io import BytesIO

from docx import Document
from pypdf import PdfWriter

from ai_check import extract_uploaded_text, score_chunks


class FakeBackend:
    last_class = "ChatGPT"

    def score(self, _: str) -> float:
        return 0.75


class UploadAnalysisTests(unittest.TestCase):
    def test_extracts_uploaded_txt_without_saving_it(self) -> None:
        self.assertEqual(
            extract_uploaded_text("notes.txt", b"First line.\nSecond line."),
            "First line.\nSecond line.",
        )

    def test_extracts_uploaded_docx(self) -> None:
        document = Document()
        document.add_paragraph("A paragraph from an uploaded document.")
        output = BytesIO()
        document.save(output)

        self.assertIn(
            "A paragraph from an uploaded document.",
            extract_uploaded_text("report.docx", output.getvalue()),
        )

    def test_extracts_uploaded_pdf(self) -> None:
        pdf = PdfWriter()
        pdf.add_blank_page(width=100, height=100)
        output = BytesIO()
        pdf.write(output)

        self.assertEqual(extract_uploaded_text("scan.pdf", output.getvalue()), "")

    def test_rejects_unsupported_upload_type(self) -> None:
        with self.assertRaisesRegex(ValueError, "Unsupported file type"):
            extract_uploaded_text("report.rtf", b"content")

    def test_scored_results_retain_full_segment_text(self) -> None:
        text = "This is the complete segment that should appear in the report."

        result = score_chunks([text], FakeBackend())[0]

        self.assertEqual(result.text, text)
        self.assertEqual(result.ai_prob, 0.75)
        self.assertEqual(result.label, "ChatGPT")


if __name__ == "__main__":
    unittest.main()
