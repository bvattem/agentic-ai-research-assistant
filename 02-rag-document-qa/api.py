from fastapi import FastAPI

from schemas import ChatRequest, ChatResponse, Source

from vector_store import initialize_vector_store
from chat import ask_question, collect_sources

app = FastAPI(
    title="RAG Document Q&A API",
    description="Ask questions about your PDF documents using Retrieval-Augmented Generation (RAG).",
    version="1.0.0"
)

vector_store = initialize_vector_store()


@app.get("/")
def root():
    return {"message": "RAG Document Q&A API is running"}


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    answer, documents = ask_question(
        vector_store,
        request.question
    )

    return ChatResponse(
        answer=answer,
        sources=[
            Source(file=file, page=page)
            for file, page in collect_sources(documents)
        ]
    )
