"""
Upgrade 2 — Policy PDF Loader.
Extracts text from multi-page PDF insurance policies for the RAG pipeline.
"""

import os
import tempfile


def extract_text_from_pdf(pdf_path):
    """Read all pages from a PDF and return the combined text."""
    from pypdf import PdfReader

    reader = PdfReader(pdf_path)
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(pages).strip()


def prepare_policy_text_file(policy_path):
    """
    If policy_path is a PDF, extract its text into a temporary .txt file
    and return that path. Otherwise return policy_path as-is.
    """
    if not policy_path.lower().endswith(".pdf"):
        return policy_path

    extracted_text = extract_text_from_pdf(policy_path)
    if not extracted_text:
        raise ValueError(f"No readable text found in PDF: {policy_path}")

    with tempfile.NamedTemporaryFile(
        delete=False, suffix=".txt", mode="w", encoding="utf-8"
    ) as tmp:
        tmp.write(extracted_text)
        return tmp.name
