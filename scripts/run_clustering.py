"""
Clustering pipeline.

Loads pre-computed embeddings, fits PCA + GMM with BIC optimization,
saves models, and updates ChromaDB metadata with cluster assignments.
"""

import json
import logging
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.config import settings
from app.clustering.gmm_clustering import GMMClustering
from app.vectorstore.chroma_store import ChromaStore

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


def load_embeddings() -> tuple:
    """Load pre-computed embeddings and doc IDs saved by prepare_data.py."""
    embeddings_path = Path(settings.SAVED_MODELS_DIR) / "embeddings.npy"
    doc_ids_path = Path(settings.SAVED_MODELS_DIR) / "doc_ids.npy"

    if not embeddings_path.exists():
        raise RuntimeError(f"Embeddings not found at {embeddings_path}. Run scripts/prepare_data.py first.")
    if not doc_ids_path.exists():
        raise RuntimeError(f"Doc IDs not found at {doc_ids_path}. Run scripts/prepare_data.py first.")

    embeddings = np.load(str(embeddings_path))
    doc_ids = np.load(str(doc_ids_path), allow_pickle=True)
    logger.info(f"Embeddings loaded: shape={embeddings.shape}")
    return embeddings, doc_ids


def update_chroma_metadata(chroma: ChromaStore, doc_ids: np.ndarray, cluster_probs: np.ndarray) -> None:
    """Update each document's cluster assignment in ChromaDB metadata."""
    logger.info(f"Updating ChromaDB metadata for {len(doc_ids)} documents...")
    batch_size = 100
    total = len(doc_ids)
    failed = 0

    for start in range(0, total, batch_size):
        end = min(start + batch_size, total)
        batch_ids = doc_ids[start:end]
        batch_probs = cluster_probs[start:end]

        for doc_id, probs in zip(batch_ids, batch_probs):
            try:
                chroma.update_cluster_metadata(
                    doc_id=str(doc_id),
                    dominant_cluster=int(np.argmax(probs)),
                    cluster_probs=probs.tolist(),
                )
            except Exception as e:
                failed += 1
                if failed <= 5:
                    logger.warning(f"Failed to update {doc_id}: {e}")

        logger.info(f"Updated metadata for documents {start} to {end} of {total}")

    if failed > 0:
        logger.warning(f"Total failed metadata updates: {failed}")
    logger.info("ChromaDB metadata update complete")


def log_cluster_summary(cluster_probs: np.ndarray) -> None:
    """Log document counts and confidence per cluster."""
    n_clusters = cluster_probs.shape[1]
    dominant_clusters = np.argmax(cluster_probs, axis=1)

    logger.info("=" * 40)
    logger.info("Cluster Assignment Summary")
    logger.info("=" * 40)

    for cluster_id in range(n_clusters):
        mask = dominant_clusters == cluster_id
        count = mask.sum()
        if count > 0:
            avg_confidence = cluster_probs[mask, cluster_id].mean()
            logger.info(f"Cluster {cluster_id:3d}: {count:5d} documents — avg confidence: {avg_confidence:.4f}")

    boundary_count = (cluster_probs.max(axis=1) < 0.40).sum()
    logger.info(f"Boundary documents (max prob < 0.40): {boundary_count}")
    logger.info("=" * 40)


def main() -> None:
    logger.info("=" * 60)
    logger.info("Starting clustering pipeline")
    logger.info("=" * 60)

    os.makedirs(settings.SAVED_MODELS_DIR, exist_ok=True)

    try:
        embeddings, doc_ids = load_embeddings()
    except RuntimeError as e:
        logger.error(str(e))
        sys.exit(1)

    gmm_clustering = GMMClustering()
    bic_scores = gmm_clustering.fit(embeddings=embeddings, n_components=settings.PCA_COMPONENTS)
    logger.info(f"Clustering complete: {gmm_clustering.n_clusters} clusters selected")

    bic_path = Path(settings.SAVED_MODELS_DIR) / "bic_scores.json"
    with open(str(bic_path), "w") as f:
        json.dump({str(k): v for k, v in bic_scores.items()}, f, indent=2)

    gmm_clustering.save_models(saved_models_dir=settings.SAVED_MODELS_DIR)

    cluster_probs = gmm_clustering.predict_proba(embeddings)
    np.save(str(Path(settings.SAVED_MODELS_DIR) / "cluster_probs.npy"), cluster_probs)

    chroma = ChromaStore(persist_dir=settings.CHROMA_PERSIST_DIR, collection_name=settings.COLLECTION_NAME)
    if chroma.is_empty():
        logger.error("ChromaDB collection is empty. Run scripts/prepare_data.py first.")
        sys.exit(1)

    update_chroma_metadata(chroma=chroma, doc_ids=doc_ids, cluster_probs=cluster_probs)
    log_cluster_summary(cluster_probs)

    logger.info("=" * 60)
    logger.info(f"Clustering pipeline complete — {gmm_clustering.n_clusters} clusters, {len(embeddings)} documents")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()