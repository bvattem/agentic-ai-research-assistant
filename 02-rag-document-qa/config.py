"""Project configuration.

The chat model is chosen with LLM_PROVIDER in .env:

    LLM_PROVIDER=openai       -> GPT via the OpenAI API (default)
    LLM_PROVIDER=huggingface  -> LLaMA via Hugging Face Transformers
    LLM_PROVIDER=ollama       -> local model via Ollama

LLM_MODEL optionally overrides the provider's default model.

Embeddings follow LLM_PROVIDER unless EMBEDDING_PROVIDER is set
(EMBEDDING_MODEL overrides the embedding model).

Documents: every PDF in DOCS_PATH (default: the data/ folder) is indexed.
The index is rebuilt automatically when the PDFs or embedding settings change.
"""

import os

from dotenv import load_dotenv

load_dotenv()


class ConfigError(RuntimeError):
    """A setup problem the user can fix (missing key, unknown provider, missing package)."""


def require_env(name: str, purpose: str) -> str:
    value = os.getenv(name, "").strip()

    if not value:
        raise ConfigError(f"{purpose} needs {name}. Add it to the .env file in this folder.")

    return value


def _import_error(provider: str, packages: str) -> ConfigError:
    return ConfigError(
        f"LLM_PROVIDER={provider} needs extra packages. Install them with: pip install {packages}"
    )

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

TEMPERATURE = 0

DOCS_PATH = os.path.join(PROJECT_DIR, os.getenv("DOCS_PATH", "data"))

DATABASE_PATH = os.path.join(PROJECT_DIR, "database")

COLLECTION_NAME = "pdf_documents"

CHUNK_SIZE = 1000

CHUNK_OVERLAP = 200

RETRIEVAL_K = 3

DEFAULT_PROVIDER = "openai"

DEFAULT_MODELS = {
    "openai": "gpt-4o-mini",
    "huggingface": "meta-llama/Llama-3.1-8B-Instruct",
    "ollama": "qwen3:4b",
}


def get_provider() -> str:
    provider = os.getenv("LLM_PROVIDER", DEFAULT_PROVIDER).strip().lower()

    if provider not in DEFAULT_MODELS:
        raise ConfigError(
            f"Unknown LLM_PROVIDER '{provider}'. "
            f"Use one of: {', '.join(DEFAULT_MODELS)}."
        )

    return provider


def get_model_name(provider: str) -> str:
    return os.getenv("LLM_MODEL") or DEFAULT_MODELS[provider]


def _openai_llm(model: str):
    require_env("OPENAI_API_KEY", "LLM_PROVIDER=openai")

    try:
        from langchain_openai import ChatOpenAI
    except ImportError:
        raise _import_error("openai", "langchain-openai") from None

    return ChatOpenAI(model=model, temperature=TEMPERATURE)


def _huggingface_llm(model: str):
    try:
        import transformers  # noqa: F401  (needed by HuggingFacePipeline)
        from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
    except ImportError:
        raise _import_error(
            "huggingface", "langchain-huggingface transformers torch accelerate"
        ) from None

    # HF_TOKEN is read automatically by huggingface_hub; gated models such as
    # LLaMA need it, plus accepting the model license on huggingface.co.
    llm = HuggingFacePipeline.from_model_id(
        model_id=model,
        task="text-generation",
        device_map="auto",
        pipeline_kwargs={
            "max_new_tokens": 1024,
            "do_sample": False,
            "return_full_text": False,
        },
    )

    return ChatHuggingFace(llm=llm)


def _ollama_llm(model: str):
    try:
        from langchain_ollama import ChatOllama
    except ImportError:
        raise _import_error("ollama", "langchain-ollama") from None

    return ChatOllama(model=model, temperature=TEMPERATURE)


_BUILDERS = {
    "openai": _openai_llm,
    "huggingface": _huggingface_llm,
    "ollama": _ollama_llm,
}

_cached_llm = None


def get_llm():
    """Return the chat model for the configured provider (built once, then reused)."""
    global _cached_llm

    if _cached_llm is None:
        provider = get_provider()
        _cached_llm = _BUILDERS[provider](get_model_name(provider))

    return _cached_llm


# ---------------------------------------------------------------- embeddings

DEFAULT_EMBEDDING_MODELS = {
    "openai": "text-embedding-3-small",
    "huggingface": "sentence-transformers/all-MiniLM-L6-v2",
    "ollama": "nomic-embed-text",
}


def get_embedding_provider() -> str:
    provider = (os.getenv("EMBEDDING_PROVIDER") or get_provider()).strip().lower()

    if provider not in DEFAULT_EMBEDDING_MODELS:
        raise ConfigError(
            f"Unknown EMBEDDING_PROVIDER '{provider}'. "
            f"Use one of: {', '.join(DEFAULT_EMBEDDING_MODELS)}."
        )

    return provider


def get_embedding_model_name(provider: str) -> str:
    return os.getenv("EMBEDDING_MODEL") or DEFAULT_EMBEDDING_MODELS[provider]


def get_embeddings():
    provider = get_embedding_provider()
    model = get_embedding_model_name(provider)

    if provider == "openai":
        require_env("OPENAI_API_KEY", "OpenAI embeddings")

        try:
            from langchain_openai import OpenAIEmbeddings
        except ImportError:
            raise _import_error("openai", "langchain-openai") from None

        return OpenAIEmbeddings(model=model)

    if provider == "huggingface":
        try:
            import sentence_transformers  # noqa: F401  (needed by HuggingFaceEmbeddings)
            from langchain_huggingface import HuggingFaceEmbeddings
        except ImportError:
            raise _import_error(
                "huggingface", "langchain-huggingface sentence-transformers"
            ) from None

        return HuggingFaceEmbeddings(model_name=model)

    try:
        from langchain_ollama import OllamaEmbeddings
    except ImportError:
        raise _import_error("ollama", "langchain-ollama") from None

    return OllamaEmbeddings(model=model)


def check_setup():
    """Fail early with a readable message if keys, provider or packages are missing."""

    get_llm()

    get_embeddings()
