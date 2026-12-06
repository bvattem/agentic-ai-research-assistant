from config import get_llm, RETRIEVAL_K


def collect_sources(documents):
    """Return sorted (file, page) pairs for the retrieved chunks (pages are 1-based)."""

    sources = set()

    for document in documents:

        page = document.metadata.get("page")

        if page is not None:
            sources.add((document.metadata.get("file", "document"), page + 1))

    return sorted(sources)


def ask_question(vector_store, question):

    retriever = vector_store.as_retriever(
        search_kwargs={
            "k": RETRIEVAL_K
        }
    )

    documents = retriever.invoke(question)

    context = "\n\n".join(
        document.page_content
        for document in documents
    )

    prompt = f"""
You are a helpful AI assistant.

Answer the question using ONLY the provided context.

If the answer cannot be found in the context, say:
"I could not find this information in the document."

Context:
----------------
{context}
----------------

Question:
{question}

Answer:
"""

    response = get_llm().invoke(prompt)

    return response.content, documents