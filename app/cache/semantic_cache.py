"""Cluster-aware semantic cache built from scratch using np.dot similarity."""

import logging
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

from app.config import settings

logger = logging.getLogger(__name__)


class SemanticCache:
    """
    In-memory semantic cache partitioned by GMM cluster assignment.

    Lookup complexity: O(n/k) where n = total entries, k = cluster count.
    Similarity: np.dot(a, b) — valid because all embeddings are L2 normalized.
    """

    def __init__(self, threshold: float = settings.SIMILARITY_THRESHOLD) -> None:
        self.cache: Dict[int, List[Dict]] = {}
        self.threshold: float = threshold
        self.hit_count: int = 0
        self.miss_count: int = 0
        logger.info(f"SemanticCache initialized (threshold={self.threshold})")

    @property
    def total_entries(self) -> int:
        return sum(len(bucket) for bucket in self.cache.values())

    @property
    def hit_rate(self) -> float:
        total = self.hit_count + self.miss_count
        return round(self.hit_count / total, 4) if total > 0 else 0.0

    def lookup(
        self, query_embedding: np.ndarray, cluster_probs: np.ndarray
    ) -> Tuple[Optional[str], Optional[float], Optional[str]]:
        """
        Look up query in cache. Returns (result, score, matched_query) or (None, None, None).

        Only searches the bucket matching the query's dominant cluster.
        """
        dominant_cluster = int(np.argmax(cluster_probs))
        bucket = self.cache.get(dominant_cluster, [])

        if not bucket:
            self.miss_count += 1
            return None, None, None

        best_score = -1.0
        best_entry = None

        for entry in bucket:
            sim = float(np.dot(query_embedding, entry["embedding"]))
            if sim > best_score:
                best_score = sim
                best_entry = entry

        if best_score >= self.threshold:
            self.hit_count += 1
            logger.info(
                f"Cache HIT — cluster {dominant_cluster} — "
                f"similarity {best_score:.4f} — matched: '{best_entry['query'][:50]}...'"
            )
            return best_entry["result"], round(best_score, 4), best_entry["query"]

        self.miss_count += 1
        logger.info(
            f"Cache MISS — cluster {dominant_cluster} — "
            f"best similarity {best_score:.4f} < {self.threshold}"
        )
        return None, None, None

    def store(
        self, query: str, embedding: np.ndarray,
        result: str, cluster_probs: np.ndarray,
    ) -> None:
        """Store a query result in the appropriate cluster bucket."""
        dominant_cluster = int(np.argmax(cluster_probs))
        entry = {
            "query": query,
            "embedding": embedding.copy(),
            "result": result,
            "dominant_cluster": dominant_cluster,
            "cluster_probs": cluster_probs.copy(),
            "timestamp": time.time(),
        }

        if dominant_cluster not in self.cache:
            self.cache[dominant_cluster] = []
        self.cache[dominant_cluster].append(entry)

        logger.info(
            f"Cache STORE — cluster {dominant_cluster} — "
            f"query: '{query[:50]}' — total entries: {self.total_entries}"
        )

    def get_stats(self) -> Dict:
        return {
            "total_entries": self.total_entries,
            "hit_count": self.hit_count,
            "miss_count": self.miss_count,
            "hit_rate": self.hit_rate,
        }

    def flush(self) -> int:
        """Clear all entries and reset statistics. Returns count removed."""
        entries_removed = self.total_entries
        self.cache.clear()
        self.hit_count = 0
        self.miss_count = 0
        logger.info(f"Cache flushed — {entries_removed} entries removed")
        return entries_removed