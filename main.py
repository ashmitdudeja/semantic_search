"""FastAPI application entry point with lifespan resource management."""

import logging
import sys
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI

from app.api.routes import router
from app.cache.semantic_cache import SemanticCache
from app.clustering.gmm_clustering import GMMClustering
from app.config import settings
from app.embeddings.embedder import Embedder
from app.vectorstore.chroma_store import ChromaStore

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator:
    """Load all models and services at startup, clean up on shutdown."""
    logger.info("Starting Semantic Search Service")

    embedder = Embedder(model_name=settings.MODEL_NAME)
    app.state.embedder = embedder

    gmm_clustering = GMMClustering()
    gmm_clustering.load_models(saved_models_dir=settings.SAVED_MODELS_DIR)
    app.state.gmm = gmm_clustering

    chroma = ChromaStore(
        persist_dir=settings.CHROMA_PERSIST_DIR,
        collection_name=settings.COLLECTION_NAME,
    )
    app.state.chroma = chroma

    if chroma.is_empty():
        raise RuntimeError("ChromaDB collection is empty. Run scripts/prepare_data.py first.")

    cache = SemanticCache(threshold=settings.SIMILARITY_THRESHOLD)
    app.state.cache = cache
    app.state.top_k = settings.TOP_K_RESULTS

    logger.info(
        f"Service ready — model={settings.MODEL_NAME}, "
        f"clusters={gmm_clustering.n_clusters}, "
        f"documents={chroma.count()}"
    )

    yield

    logger.info(f"Shutting down. Final cache stats: {cache.get_stats()}")


app = FastAPI(
    title="Semantic Search System",
    description="Semantic search with GMM fuzzy clustering and cluster-aware caching.",
    version="1.0.0",
    lifespan=lifespan,
)

app.include_router(router)


@app.get("/health")
async def health_check() -> dict:
    return {"status": "healthy", "service": "semantic-search", "version": "1.0.0"}