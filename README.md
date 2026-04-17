# Vector Quantization in RAG Systems — Hands-On Notebook

A teaching notebook that demonstrates **Vector Quantization** techniques in a RAG (Retrieval-Augmented Generation) pipeline using **Qdrant** with support for both **OpenAI** and **open-source** embedding models.

## What You'll Learn

- Build a **Naive RAG pipeline** with Qdrant as the vector database
- Apply three quantization methods: **Scalar**, **Product**, and **Binary**
- Compare memory footprint, search speed, and accuracy across methods
- Use **rescoring** and **oversampling** to recover accuracy
- Switch quantization methods at runtime without data loss
- Configure disk/memory distribution for production deployments

## Prerequisites

- **Python 3.13+** with [uv](https://docs.astral.sh/uv/) package manager
- **Docker** and **Docker Compose**
- **OpenAI API key** (only if using OpenAI embedding provider)

## Quick Start

### 1. Clone and install dependencies

```bash
git clone <repo-url>
cd vector-quantization
uv sync
```

### 2. Start Qdrant locally

```bash
docker compose up -d
```

Verify Qdrant is running:

```bash
curl http://localhost:6333/collections
```

### 3. Configure environment variables

```bash
cp .env.example .env
```

Edit `.env` and choose your embedding provider:

#### Option A: OpenAI (requires API key)

```
EMBEDDING_PROVIDER=openai
OPENAI_API_KEY=sk-your-actual-api-key-here
```

#### Option B: Local open-source model (no API key needed)

```
EMBEDDING_PROVIDER=local
```

This uses `BAAI/bge-large-en-v1.5` (1024 dims) via `sentence-transformers`. The model downloads automatically on first run (~1.3 GB).

### 4. Launch the notebook

```bash
uv run jupyter lab notebooks/vector_quantization.ipynb
```

## Project Structure

```
vector-quantization/
├── docker-compose.yml           # Qdrant local setup
├── pyproject.toml               # Python dependencies (uv)
├── .env.example                 # Environment variable template
├── .env                         # Your local config (gitignored)
├── data/
│   └── documents.json           # Document corpus (70 docs, 10 categories)
├── notebooks/
│   └── vector_quantization.ipynb # Main teaching notebook
└── README.md
```

### Adding More Documents

Edit `data/documents.json` to add documents. Each entry needs `id`, `text`, and `category`:

```json
{
  "id": 71,
  "text": "Your document text here...",
  "category": "your-category"
}
```

More documents with overlapping topics create tighter vector clusters, making quantization effects more visible in comparisons.

## Notebook Contents

| Part | Topic | Description |
|------|-------|-------------|
| A | Naive RAG Baseline | Standard RAG with no quantization (float32) |
| B | Scalar Quantization | float32 → int8, 4x compression, ~99% accuracy |
| C | Product Quantization | Sub-vector codebooks, up to 64x compression |
| D | Binary Quantization | float32 → 1-bit, 32x compression, up to 40x speed |
| E | Rescoring & Oversampling | Recover accuracy via two-stage search |
| F | Disabling Quantization | Temporarily ignore quantization for comparison |
| G | Performance Comparison | Multi-query benchmark across all methods |
| H | Runtime Switching | Change quantization on existing collections |
| I | Disk vs Memory Config | Production-ready RAM optimization |

## Quantization Methods Comparison

| Method | Compression | Speed | Accuracy | Best For |
|--------|-------------|-------|----------|----------|
| Scalar (int8) | 4x | ~2x faster | ~99% | General-purpose default |
| Binary (1-bit) | 32x | ~40x faster | ~95% | Speed & memory critical |
| Product (x32) | 32x | Slower indexing | ~70% | Maximum memory savings |

## Embedding Providers

| Provider | Model | Dimensions | Requires API Key |
|----------|-------|-----------|-----------------|
| OpenAI | text-embedding-3-small | 1536 | Yes |
| Local | BAAI/bge-large-en-v1.5 | 1024 | No |

Both models have 1024+ dimensions, making them suitable for all quantization methods including binary.

## Tech Stack

- **Vector DB**: [Qdrant](https://qdrant.tech/) (local via Docker)
- **Embeddings**: OpenAI or [sentence-transformers](https://www.sbert.net/) (configurable)
- **Language**: Python 3.13
- **Package Manager**: [uv](https://docs.astral.sh/uv/)

## References

- [What is Vector Quantization? — Qdrant Blog](https://qdrant.tech/articles/what-is-vector-quantization/)
- [Qdrant Quantization Documentation](https://qdrant.tech/documentation/manage-data/quantization/)
- [Binary Quantization — 40x Faster Search](https://qdrant.tech/articles/binary-quantization/)

## Stopping Qdrant

```bash
docker compose down
```

To remove stored data:

```bash
docker compose down -v
```