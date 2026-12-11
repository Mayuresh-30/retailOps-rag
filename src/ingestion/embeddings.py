
from langchain_huggingface import HuggingFaceEmbeddings

from src.config import EMBEDDING_MODEL


def create_embedding_model() -> HuggingFaceEmbeddings:
    """
    Initialize the local HuggingFace embedding model.

    The model is used for both document and query embeddings.
    """

    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={
            "device": "cpu",
        },
        encode_kwargs={
            "normalize_embeddings": True,
        },
    )
