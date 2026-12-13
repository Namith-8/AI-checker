# py -m pip install python-docx transformers torch
import docx
from transformers import pipeline
import torch

def extract_paragraphs(docx_path):
    """Reads a .docx file and returns non-empty paragraphs."""
    doc = docx.Document(docx_path)
    paragraphs = [p.text.strip() for p in doc.paragraphs if len(p.text.strip()) > 30]
    return paragraphs

def analyze_docx(docx_path):
    print(f"Loading detection model...")
    # Load an open-source text classification pipeline for AI detection
    device = 0 if torch.cuda.is_available() else -1
    detector = pipeline(
        "text-classification",
        model="roberta-base-openai-detector",
        device=device,
        truncation=True,
        max_length=512
    )

    paragraphs = extract_paragraphs(docx_path)
    if not paragraphs:
        print("No substantial text found in the document.")
        return

    print(f"Analyzing {len(paragraphs)} paragraphs in '{docx_path}'...\n")

    ai_scores = []

    for i, para in enumerate(paragraphs, start=1):
        result = detector(para)[0]
        label = result['label']      # 'Fake' (AI) or 'Real' (Human)
        confidence = result['score']

        # Convert score to an "AI Probability" percentage
        ai_prob = confidence if label == 'Fake' else (1 - confidence)
        ai_scores.append(ai_prob)

        status = "FLAGGED (AI-like)" if ai_prob > 0.65 else "Likely Human"
        print(f"Paragraph {i}: {ai_prob:.1%} AI probability -> {status}")
        if ai_prob > 0.65:
            print(f"   Excerpt: \"{para[:100]}...\"\n")

    overall_score = sum(ai_scores) / len(ai_scores)
    print("-" * 50)
    print(f"Overall Document AI Likelihood: {overall_score:.1%}")

if __name__ == "__main__":
    # Replace with the path to your .docx file
    file_path = "my_document.docx"
    analyze_docx(file_path)
