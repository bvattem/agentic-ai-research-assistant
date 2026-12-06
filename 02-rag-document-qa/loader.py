import os

from langchain_community.document_loaders import PyPDFLoader


def find_pdfs(path):
    """Return the PDF files to index: a single PDF, or every PDF in a folder."""

    if os.path.isfile(path):
        return [path] if path.lower().endswith(".pdf") else []

    os.makedirs(path, exist_ok=True)

    return sorted(
        os.path.join(path, name)
        for name in os.listdir(path)
        if name.lower().endswith(".pdf")
    )


def load_pdf(path):

    loader = PyPDFLoader(path)

    documents = loader.load()

    for document in documents:
        document.metadata["file"] = os.path.basename(path)

    return documents


def load_pdfs(paths):

    documents = []

    for path in paths:
        documents.extend(load_pdf(path))

    return documents
