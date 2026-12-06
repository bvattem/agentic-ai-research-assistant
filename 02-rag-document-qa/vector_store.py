import hashlib
import json
import os

from langchain_chroma import Chroma

from config import (
    ConfigError,
    DOCS_PATH,
    DATABASE_PATH,
    COLLECTION_NAME,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    get_embeddings,
    get_embedding_provider,
    get_embedding_model_name,
)

from loader import find_pdfs, load_pdfs
from splitter import split_documents


INDEX_INFO_FILE = os.path.join(DATABASE_PATH, "index_info.json")


def file_hash(path):

    digest = hashlib.sha256()

    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def build_index_info(pdf_paths):
    """Describe what the index was built from, so changes can be detected."""

    provider = get_embedding_provider()

    return {
        "documents": {
            os.path.basename(path): file_hash(path)
            for path in pdf_paths
        },
        "embedding_provider": provider,
        "embedding_model": get_embedding_model_name(provider),
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
    }


def read_index_info():

    try:
        with open(INDEX_INFO_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def write_index_info(info):

    with open(INDEX_INFO_FILE, "w", encoding="utf-8") as f:
        json.dump(info, f, indent=4)


def create_vector_store(chunks):

    embeddings = get_embeddings()

    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=DATABASE_PATH,
        collection_name=COLLECTION_NAME
    )

    return vector_store


def load_vector_store():

    embeddings = get_embeddings()

    vector_store = Chroma(
        persist_directory=DATABASE_PATH,
        embedding_function=embeddings,
        collection_name=COLLECTION_NAME
    )

    return vector_store


def clear_vector_store():
    """Remove the old collection so the index can be rebuilt from scratch."""

    Chroma(
        persist_directory=DATABASE_PATH,
        collection_name=COLLECTION_NAME
    ).delete_collection()


def vector_store_exists():

    return os.path.exists(DATABASE_PATH) and bool(os.listdir(DATABASE_PATH))


def initialize_vector_store():

    pdf_paths = find_pdfs(DOCS_PATH)

    if not pdf_paths:
        raise ConfigError(
            f"No PDF files found in '{DOCS_PATH}'. "
            "Add one or more PDFs to the data/ folder and run again."
        )

    current_info = build_index_info(pdf_paths)

    if vector_store_exists() and read_index_info() == current_info:
        print("Loading existing vector store...")
        return load_vector_store()

    if vector_store_exists():
        print("Documents or embedding settings changed. Rebuilding the index...")
        clear_vector_store()
    else:
        print("No vector store found.")

    print(f"Loading {len(pdf_paths)} PDF file(s)...")

    documents = load_pdfs(pdf_paths)

    print(f"Loaded {len(documents)} pages.")

    print("Splitting documents...")

    chunks = split_documents(documents)

    print(f"Created {len(chunks)} chunks.")

    print("Generating embeddings...")

    vector_store = create_vector_store(chunks)

    write_index_info(current_info)

    print("Vector store created.")

    return vector_store
