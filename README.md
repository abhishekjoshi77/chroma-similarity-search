# Semantic Search Lab with ChromaDB

A practical Python project that demonstrates advanced semantic search and metadata filtering using **ChromaDB**.

This repo includes two complete examples:
- `books_advanced_search.py`: semantic search over a curated books dataset
- `similarity_employeedata.py`: semantic search over employee profiles with rich metadata filters

## Why This Project

This project is designed to show how modern vector search works in real workflows:
- Embed text records and store them in Chroma collections
- Retrieve semantically similar results for natural-language queries
- Combine vector similarity with structured metadata filters (`$and`, `$in`, `$gte`)
- Run fully offline with a deterministic local embedding fallback

## Project Structure

```text
.
├── books_advanced_search.py      # Book dataset + advanced semantic queries
├── similarity_employeedata.py    # Employee dataset + combined search examples
├── embedding_provider.py         # Embedding strategy (local fallback + optional transformer)
├── requirements.txt              # Python dependencies
└── README.md
```

## Key Features

- Advanced similarity search with ranked nearest matches
- Metadata filtering by categorical and numeric fields
- Combined search: semantic query + filter constraints
- Optional SentenceTransformer embeddings
- Offline-safe fallback via `LocalHashEmbeddingFunction`
- Telemetry disabled for local-friendly execution

## Tech Stack

- Python 3.10+
- [ChromaDB](https://github.com/chroma-core/chroma)
- [sentence-transformers](https://www.sbert.net/) (optional runtime embedding model)

## Quick Start

### 1. Create and activate virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the examples

```bash
python books_advanced_search.py
python similarity_employeedata.py
```

## Embedding Modes

`embedding_provider.py` supports two modes:

1. Default (offline): deterministic local hash embeddings
2. Optional transformer model: `all-MiniLM-L6-v2`

Enable transformer mode:

```bash
export USE_SENTENCE_TRANSFORMER=1
python books_advanced_search.py
```

If model loading fails, the code automatically falls back to local embeddings.

## Example Query Types

- Similarity only:
  - `"magical fantasy adventure"`
  - `"Python developer with web development experience"`
- Metadata only:
  - books in `Fantasy` or `Science Fiction`
  - employees with `experience >= 10`
- Combined:
  - semantic query + `genre=Dystopian` + `rating>=4.0`
  - semantic query + `experience>=8` + location filter

## How It Works

1. Build text documents from structured records
2. Add records to a Chroma collection with metadata
3. Query by text to perform nearest-neighbor similarity search
4. Apply metadata filters for precise retrieval
5. Print ranked results with context fields

## Troubleshooting

- `ModuleNotFoundError`: ensure the virtual environment is active and dependencies are installed
- Slow first run with transformer mode: model download can take time
- Empty or weak results: try alternate query phrasing and broader filters

## Next Improvements

- Add persistence (`PersistentClient`) to retain collections across runs
- Add benchmark script to compare local vs transformer embedding quality
- Add unit tests for search/filter behavior
- Add a minimal CLI for interactive querying

## License

For learning and experimentation. Add your preferred license before production use.

