"""
Main entry point.

Tests:

1. Dataset Loader
2. Embedding Service
3. FAISS Index
"""

from app.services.paper_loader import PaperLoader
from app.services.embedding_service import EmbeddingService
from app.services.faiss_service import FAISSService


def main():

    print("=" * 60)
    print("SearchResPapers")
    print("=" * 60)

    # -----------------------------
    # Load Dataset
    # -----------------------------
    loader = PaperLoader()

    df = loader.load_data()

    print(f"\nLoaded {len(df)} papers.")

    # -----------------------------
    # Prepare Text
    # -----------------------------
    abstracts = df["abstract"].tolist()[:100]

    # -----------------------------
    # Generate Embeddings
    # -----------------------------
    embedder = EmbeddingService()

    embeddings = embedder.generate_embeddings(
        abstracts
    )

    print("\nEmbedding generation completed.")
    print(f"Embedding shape : {embeddings.shape}")

    # -----------------------------
    # Build FAISS Index
    # -----------------------------
    faiss_service = FAISSService()

    faiss_service.build_index(
        embeddings
    )

    # -----------------------------
    # Save Embeddings
    # -----------------------------
    faiss_service.save_embeddings(
        embeddings
    )

    # -----------------------------
    # Save FAISS Index
    # -----------------------------
    faiss_service.save_index()

    print("\nEverything completed successfully!")


if __name__ == "__main__":
    main()
    