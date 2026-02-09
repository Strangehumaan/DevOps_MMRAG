import os
from PyPDF2 import PdfReader
from docx import Document

def load_text(file_path):
    """
    Load text from PDF or DOCX files for offline RAG processing.
    """
    extension = os.path.splitext(file_path)[1].lower()

    if extension == ".pdf":
        reader = PdfReader(file_path)
        text = ""
        for page in reader.pages:
            text += page.extract_text()
        return text

    elif extension == ".docx":
        doc = Document(file_path)
        return "\n".join(p.text for p in doc.paragraphs)

    else:
        raise ValueError("Unsupported file format")
