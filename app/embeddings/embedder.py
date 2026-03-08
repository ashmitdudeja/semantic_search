"""Sentence transformer embedding pipeline with L2 normalization."""

import logging
from typing import List

import numpy as np
from sentence_transformers import SentenceTransformer

from app.config import settings

logger = logging.getLogger(__name__)


class Embedder:
    """Wraps SentenceTransformer with batch processing and L2 normalization."""

    def __init__(self, model_name: str = settings.MODEL_NAME) -> None:
        logger.info(f"Loading embedding model: {model_name}")
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        logger.info(f"Embedding model loaded successfully: {model_name}")

    def embed_single(self, text: str) -> np.ndarray:
        """Embed a single text and return L2 normalized vector of shape (384,)."""
        raw = self.model.encode(text, convert_to_numpy=True, show_progress_bar=False)
        embedding = raw.flatten()
        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm
        else:
            logger.warning(f"Zero norm embedding for text: {text[:50]}...")
        return embedding.astype(np.float32)

    def embed_batch(
        self, texts: List[str], batch_size: int = settings.EMBEDDING_BATCH_SIZE
    ) -> np.ndarray:
        """Embed a list of texts in batches, return L2 normalized matrix (n, 384)."""
        logger.info(f"Embedding {len(texts)} texts in batches of {batch_size}")

        all_embeddings = []
        total_batches = (len(texts) + batch_size - 1) // batch_size

        for batch_idx in range(0, len(texts), batch_size):
            batch = texts[batch_idx : batch_idx + batch_size]
            current_batch = (batch_idx // batch_size) + 1
            logger.info(f"Processing batch {current_batch}/{total_batches}")

            batch_embeddings = self.model.encode(
                batch, convert_to_numpy=True,
                show_progress_bar=False, batch_size=batch_size,
            )
            all_embeddings.append(batch_embeddings)

        embeddings = np.vstack(all_embeddings)

        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        embeddings = embeddings / norms

        logger.info(f"Batch embedding complete. Output shape: {embeddings.shape}")
        return embeddings.astype(np.float32)