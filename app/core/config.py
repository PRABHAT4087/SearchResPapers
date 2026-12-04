"""
Application Configuration
"""

DATASET_NAME = "CShorten/ML-ArXiv-Papers"
DATASET_SPLIT = "train"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

BATCH_SIZE = 32

TOP_K_RESULTS = 5

FAISS_INDEX_PATH = "data/faiss_index.bin"

EMBEDDINGS_PATH = "data/embeddings.npy"