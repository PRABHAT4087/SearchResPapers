# 🔍 SearchResPapers

Semantic search engine for research papers using Sentence Transformers, FAISS, Named Entity Recognition (NER), and FastAPI.

---

## Features

- ✅ Dataset Loader (Hugging Face)
- ✅ Semantic Embedding Generation
- ✅ FAISS Vector Search
- ✅ Semantic Paper Retrieval
- ✅ Named Entity Recognition (spaCy)
- ⏳ Paper Summarization (Coming Soon)
- ⏳ FastAPI Backend
- ⏳ Streamlit UI

---

## Tech Stack

- Python
- Sentence Transformers
- FAISS
- Hugging Face Datasets
- spaCy
- Pandas
- NumPy
- FastAPI (Upcoming)
- Streamlit (Upcoming)

---

## Project Structure

```text
SearchResPapers/
│
├── app/
│   ├── core/
│   ├── models/
│   ├── services/
│   ├── utils/
│
├── data/
├── docs/
├── frontend/
├── build_index.py
├── main.py
├── requirements.txt
└── README.md
```

---

## Installation

```bash
git clone https://github.com/PRABHAT4087/SearchResPapers.git

cd SearchResPapers

pip install -r requirements.txt
```

---

## Build the FAISS Index

```bash
python build_index.py
```

---

## Run

```bash
python main.py
```

---

## Example

```text
Search Paper:

deep learning for computer vision
```

Output

```text
Rank : 1
Similarity : 89.7%

Title :
Vision Transformers for Image Recognition

Abstract :
...
```

---

## Roadmap

- [x] Dataset Loader
- [x] Embedding Service
- [x] FAISS Indexing
- [x] Semantic Search
- [x] Named Entity Recognition
- [ ] Entity-Aware Search
- [ ] Paper Summarization
- [ ] FastAPI REST API
- [ ] Streamlit Web App
- [ ] Docker Deployment

---

## Author

**Prabhat Chauhan**

GitHub: https://github.com/PRABHAT4087
