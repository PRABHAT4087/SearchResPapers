"""
faiss_service.py

Handles FAISS index creation, saving, loading,
and semantic search.
"""

from pathlib import Path

import faiss
import numpy as np

from app.core.config import (
    EMBEDDINGS_PATH,
    FAISS_INDEX_PATH,
)


class FAISSService:
    """
    Service responsible for FAISS indexing,
    saving, loading and semantic search.
    """

    def __init__(self):
        self.index = None

    def build_index(
        self,
        embeddings: np.ndarray,
    ) -> None:
        """
        Build a FAISS index from embeddings.
        """

        dimension = embeddings.shape[1]

        self.index = faiss.IndexFlatL2(dimension)

        self.index.add(
            embeddings.astype(np.float32)
        )

        print(f"Indexed {self.index.ntotal} vectors.")

    def save_index(self) -> None:
        """
        Save FAISS index to disk.
        """

        Path("data").mkdir(exist_ok=True)

        faiss.write_index(
            self.index,
            FAISS_INDEX_PATH,
        )

        print("FAISS index saved successfully.")

    def load_index(self) -> None:
        """
        Load FAISS index from disk.
        """

        self.index = faiss.read_index(
            FAISS_INDEX_PATH
        )

        print("FAISS index loaded successfully.")

    def save_embeddings(
        self,
        embeddings: np.ndarray,
    ) -> None:
        """
        Save embeddings as .npy file.
        """

        np.save(
            EMBEDDINGS_PATH,
            embeddings,
        )

        print("Embeddings saved successfully.")

    def load_embeddings(
        self,
    ) -> np.ndarray:
        """
        Load saved embeddings.
        """

        embeddings = np.load(
            EMBEDDINGS_PATH
        )

        print("Embeddings loaded successfully.")

        return embeddings

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
    ):
        """
        Search the FAISS index.
        """

        if self.index is None:
            raise ValueError(
                "FAISS index is not loaded."
            )

        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(
                1,
                -1,
            )

        distances, indices = self.index.search(
            query_embedding.astype(np.float32),
            top_k,
        )

        return distances, indices