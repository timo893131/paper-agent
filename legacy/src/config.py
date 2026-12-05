# src/config.py
from dotenv import load_dotenv
import os
from openai import OpenAI

load_dotenv()

# Defaults verified against the official OpenAI model list (developers.openai.com/api/docs/models).
# Override them in .env without touching code.
# Note: the default chat model is a reasoning model. OpenAI's migration guide says
# to omit `temperature` for its latest models, so no request sets it.
DEFAULT_OPENAI_MODEL = "gpt-6-luna"
DEFAULT_OPENAI_EMBEDDING_MODEL = "text-embedding-3-small"
# Local sentence-transformers model used by ChromaDB and the abstract comparator.
DEFAULT_LOCAL_EMBEDDING_MODEL = "all-MiniLM-L6-v2"


def get_openai_client():
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY not found in environment variables")
    return OpenAI(api_key=api_key)


def get_chat_model():
    """Chat model used for all completions (OPENAI_MODEL)."""
    return os.getenv("OPENAI_MODEL") or DEFAULT_OPENAI_MODEL


def get_embedding_model():
    """OpenAI embedding model (OPENAI_EMBEDDING_MODEL)."""
    return os.getenv("OPENAI_EMBEDDING_MODEL") or DEFAULT_OPENAI_EMBEDDING_MODEL


def get_local_embedding_model():
    """Local sentence-transformers model (LOCAL_EMBEDDING_MODEL)."""
    return os.getenv("LOCAL_EMBEDDING_MODEL") or DEFAULT_LOCAL_EMBEDDING_MODEL
