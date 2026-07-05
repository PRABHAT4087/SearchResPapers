from app.services.paper_loader import PaperLoader
from app.services.embedding_service import EmbeddingService


def main():
    print("=" * 60)
    print("SearchResPapers")
    print("=" * 60)

    # Load dataset
    loader = PaperLoader()
    df = loader.load_data()

    print(f"\nLoaded {len(df)} papers")

    # Use only first 100 abstracts for testing
    abstracts = df["abstract"].tolist()[:100]

    # Generate embeddings
    embedder = EmbeddingService()
    embeddings = embedder.generate_embeddings(abstracts)

    print("\nEmbedding generation completed!")
    print(f"Embedding shape: {embeddings.shape}")

    print("\nFirst 10 values of first embedding:")
    print(embeddings[0][:10])


if __name__ == "__main__":
    main()