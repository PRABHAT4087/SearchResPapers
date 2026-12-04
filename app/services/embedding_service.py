"""
embedding_service.py

Generates semantic embeddings for research papers.
"""

from typing import List

import numpy as np
from sentence_transformers import SentenceTransformer

from app.core.config import EMBEDDING_MODEL, BATCH_SIZE


class EmbeddingService:
    """
    Service responsible for generating sentence embeddings.
    """

    def __init__(
        self,
        model_name: str = EMBEDDING_MODEL,
    ) -> None:

        print(f"Loading embedding model: {model_name}")

        self.model = SentenceTransformer(model_name)

        print("Embedding model loaded successfully.")

    def generate_embeddings(
        self,
        texts: List[str],
    ) -> np.ndarray:
        """
        Convert text into dense vector embeddings.
        """

        embeddings = self.model.encode(
            texts,
            batch_size=BATCH_SIZE,
            show_progress_bar=True,
            convert_to_numpy=True,
        )

        return embeddings