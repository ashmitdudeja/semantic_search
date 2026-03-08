# Semantic Search Engine with GMM Fuzzy Clustering & Intelligent Caching

A production-grade semantic search system built on the **20 Newsgroups** dataset, featuring **Gaussian Mixture Model (GMM) fuzzy clustering**, **PCA dimensionality reduction**, and a **custom cluster-aware semantic cache** — all built from scratch without Redis or external caching libraries.

---

## Architecture Overview

```
                      ┌─────────────────────────────────────┐
                      │           FastAPI Service            │
                      │         POST /query                  │
                      │         GET  /cache/stats            │
                      │         DELETE /cache                │
                      └──────────────┬──────────────────────┘
                                     │
                         ┌───────────▼───────────┐
                         │   Query Embedding      │
                         │   (all-MiniLM-L6-v2)   │
                         │   384-dim, L2 normed    │
                         └───────────┬────────────┘
                                     │
                    ┌────────────────▼────────────────┐
                    │   GMM Cluster Assignment         │
                    │   PCA 384→50 dim + soft probs    │
                    └────────────────┬────────────────┘
                                     │
               ┌─────────────────────▼─────────────────────┐
               │          Semantic Cache (O(n/k))           │
               │  Cluster-partitioned, dot-product lookup   │
               ├────────────┬──────────────────────────────┤
               │  Cache HIT │        Cache MISS            │
               │  Return    │   ┌──────────────────┐       │
               │  instantly │   │  ChromaDB Search  │       │
               │            │   │  cosine top-k     │       │
               │            │   └────────┬─────────┘       │
               │            │            │ store in cache   │
               └────────────┴────────────┴─────────────────┘
```

---

## Key Technical Decisions

| Decision | Why |
|---|---|
| **GMM over K-Means** | Produces probability distributions, not hard labels. A document can belong to multiple clusters simultaneously — crucial for ambiguous queries. |
| **BIC over AIC** | Stronger complexity penalty prevents overfitting to too many clusters that lack semantic coherence. |
| **PCA before GMM** | Raw 384-dim embeddings cause GMM numerical instability (singular covariance matrices). 50 components retain ~95% variance. |
| **Custom cache from scratch** | Cluster-partitioned dictionary of lists. O(n/k) lookup vs O(n) flat scan. No Redis dependency. |
| **L2 normalization everywhere** | Cosine similarity simplifies to `np.dot(a, b)` — no division needed since ‖a‖ = ‖b‖ = 1. |
| **CPU-only PyTorch** | Reduces Docker image by ~600MB. Sentence-transformers inference is fast enough on CPU for this workload. |

---

## Project Structure

```
semantic_search/
├── app/
│   ├── __init__.py
│   ├── config.py                  # Centralized env-based configuration
│   ├── api/
│   │   ├── __init__.py
│   │   └── routes.py              # FastAPI endpoint handlers
│   ├── cache/
│   │   ├── __init__.py
│   │   └── semantic_cache.py      # Custom cluster-aware semantic cache
│   ├── clustering/
│   │   ├── __init__.py
│   │   └── gmm_clustering.py      # PCA + GMM pipeline with BIC optimization
│   ├── embeddings/
│   │   ├── __init__.py
│   │   └── embedder.py            # SentenceTransformer wrapper with L2 norm
│   ├── vectorstore/
│   │   ├── __init__.py
│   │   └── chroma_store.py        # ChromaDB persistence and search
│   └── schemas/
│       ├── __init__.py
│       └── models.py              # Pydantic request/response models
├── scripts/
│   ├── prepare_data.py            # Data cleaning + embedding + ChromaDB ingestion
│   └── run_clustering.py          # PCA + GMM fitting + metadata update
├── notebooks/
│   └── analysis.ipynb             # Cluster analysis and visualization
├── main.py                        # FastAPI app with lifespan management
├── requirements.txt               # Runtime dependencies (CPU PyTorch)
├── requirements-dev.txt           # Notebook/visualization dependencies
├── Dockerfile                     # Production container
├── Dockerfile.prepare             # Data pipeline container
├── docker-compose.yml             # Full orchestration
├── .env.example                   # Configuration template
└── .gitignore
```

---

## API Endpoints

### `POST /query`

Semantic search with automatic cache lookup.

**Request:**
```json
{ "query": "how does encryption work in network security" }
```

**Response:**
```json
{
  "query": "how does encryption work in network security",
  "cache_hit": false,
  "matched_query": null,
  "similarity_score": null,
  "result": "[sci.crypt] (score: 0.8912) public key cryptography uses...\n\n[comp.security] (score: 0.8701) the ssl handshake protocol...",
  "dominant_cluster": 3
}
```

On subsequent similar queries, the cache returns instantly:
```json
{
  "query": "network encryption methods",
  "cache_hit": true,
  "matched_query": "how does encryption work in network security",
  "similarity_score": 0.91,
  "result": "[sci.crypt] (score: 0.8912) public key cryptography uses...",
  "dominant_cluster": 3
}
```

### `GET /cache/stats`

```json
{
  "total_entries": 42,
  "hit_count": 17,
  "miss_count": 25,
  "hit_rate": 0.405
}
```

### `DELETE /cache`

```json
{
  "message": "Cache cleared successfully",
  "entries_removed": 42
}
```

### `GET /health`

```json
{ "status": "healthy", "service": "semantic-search", "version": "1.0.0" }
```

---

## How the Semantic Cache Works

The cache is built entirely from scratch — no Redis, no Memcached, no external libraries.

```
Incoming Query
      │
      ▼
  Embed (384-dim, L2 normalized)
      │
      ▼
  GMM → cluster probabilities → dominant_cluster = argmax
      │
      ▼
  cache[dominant_cluster] → bucket (list of entries)
      │
      ▼
  For each entry in bucket:
      sim = np.dot(query_embedding, entry_embedding)    ← O(1) per entry
      │
      ▼
  Best sim ≥ threshold (0.85)?
      ├── YES → Cache HIT  (return stored result)
      └── NO  → Cache MISS (query ChromaDB, store result)
```

**Complexity:** O(n/k) per lookup, where n = cache entries, k = cluster count.

---

## Clustering Pipeline

```
Raw Embeddings (n × 384)
        │
        ▼
   PCA Reduction (n × 50)           # Retains ~95% variance
        │
        ▼
   BIC Sweep (k = 8 to 30)          # Fits GMM at each k, picks lowest BIC
        │
        ▼
   Final GMM (k = optimal)          # Full covariance, 3 reinitializations
        │
        ▼
   Soft Assignments (n × k)         # Each doc → probability distribution
        │
        ▼
   ChromaDB Metadata Update         # dominant_cluster + cluster_probs per doc
```

---

## Quick Start

### Option 1: Docker (Recommended)

```bash
cp .env.example .env

# Step 1: Prepare data (~15-25 min)
docker-compose run --rm prepare-data

# Step 2: Run clustering (~10-20 min)
docker-compose run --rm run-clustering

# Step 3: Start service
docker-compose up semantic-search
```

API available at `http://localhost:8000` · Swagger docs at `http://localhost:8000/docs`

### Option 2: Local venv

```bash
python -m venv venv

# Windows
.\venv\Scripts\activate
# Linux/macOS
source venv/bin/activate

pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt

# Prepare data and fit models
python scripts/prepare_data.py
python scripts/run_clustering.py

# Start service
uvicorn main:app --host 0.0.0.0 --port 8000
```

---

## Configuration

All settings are loaded from environment variables with sensible defaults:

| Variable | Default | Description |
|---|---|---|
| `SIMILARITY_THRESHOLD` | `0.85` | Min cosine similarity for cache hit |
| `MODEL_NAME` | `all-MiniLM-L6-v2` | Sentence transformer model |
| `TOP_K_RESULTS` | `5` | Documents returned per query |
| `GMM_CLUSTER_MIN` | `8` | BIC sweep minimum k |
| `GMM_CLUSTER_MAX` | `30` | BIC sweep maximum k |
| `PCA_COMPONENTS` | `50` | PCA output dimensions |
| `EMBEDDING_BATCH_SIZE` | `64` | Batch size for embedding generation |
| `MIN_DOCUMENT_WORDS` | `50` | Drop documents shorter than this |

---

## Tech Stack

| Component | Technology |
|---|---|
| API Framework | FastAPI + Uvicorn |
| Embeddings | Sentence-Transformers (`all-MiniLM-L6-v2`) |
| Vector Store | ChromaDB (persistent, cosine similarity) |
| Clustering | scikit-learn (PCA + GaussianMixture) |
| Caching | Custom-built from scratch (no Redis) |
| Validation | Pydantic v2 |
| Containerization | Docker + Docker Compose |
| Dataset | 20 Newsgroups (~18,846 documents) |

---

## Performance Characteristics

| Metric | Value |
|---|---|
| Embedding dimension | 384 |
| PCA reduced dimension | 50 (~95% variance retained) |
| Documents indexed | ~18,846 |
| Cache lookup complexity | O(n/k) |
| Cache hit latency | < 5ms |
| Cache miss latency | ~50-100ms |
| Docker image size | ~1.2GB (CPU-only PyTorch) |
