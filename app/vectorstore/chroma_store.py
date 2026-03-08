"""ChromaDB vector store interface for document storage and similarity search."""

import json
import logging
from typing import Dict, List

import chromadb
import numpy as np

from app.config import settings
from app.schemas.models import SearchResult

logger = logging.getLogger(__name__)


class ChromaStore:
    """Persistent ChromaDB wrapper with cosine similarity search."""

    def __init__(
        self,
        persist_dir: str = settings.CHROMA_PERSIST_DIR,
        collection_name: str = settings.COLLECTION_NAME,
    ) -> None:
        logger.info(f"Initializing ChromaDB at: {persist_dir}")
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.collection = self.client.get_or_create_collection(
            name=collection_name, metadata={"hnsw:space": "cosine"}
        )
        logger.info(f"ChromaDB collection ready: {collection_name} ({self.collection.count()} documents)")

    def add_documents(
        self, ids: List[str], texts: List[str],
        embeddings: np.ndarray, metadatas: List[Dict],
    ) -> None:
        """Insert documents with pre-computed embeddings into the collection."""
        logger.info(f"Inserting {len(ids)} documents into ChromaDB")
        embeddings_list = embeddings.tolist()
        batch_size = settings.EMBEDDING_BATCH_SIZE
        total = len(ids)

        for start in range(0, total, batch_size):
            end = min(start + batch_size, total)
            self.collection.add(
                ids=ids[start:end], documents=texts[start:end],
                embeddings=embeddings_list[start:end], metadatas=metadatas[start:end],
            )
            logger.info(f"Inserted documents {start} to {end} of {total}")

        logger.info(f"Insertion complete. Collection now has {self.collection.count()} documents")

    def search(
        self, query_embedding: np.ndarray, top_k: int = settings.TOP_K_RESULTS
    ) -> List[SearchResult]:
        """Return top-k most similar documents as SearchResult objects."""
        logger.info(f"Searching ChromaDB for top {top_k} results")

        results = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )

        search_results = []
        ids = results["ids"][0]
        documents = results["documents"][0]
        metadatas = results["metadatas"][0]
        distances = results["distances"][0]

        for doc_id, document, metadata, distance in zip(ids, documents, metadatas, distances):
            similarity_score = float(1 - distance)
            search_results.append(
                SearchResult(
                    doc_id=doc_id,
                    text=document[:200],
                    similarity_score=round(similarity_score, 4),
                    newsgroup_label=metadata.get("newsgroup_label", "unknown"),
                    dominant_cluster=int(metadata.get("dominant_cluster", -1)),
                )
            )

        logger.info(f"Search returned {len(search_results)} results")
        return search_results

    def update_cluster_metadata(
        self, doc_id: str, dominant_cluster: int, cluster_probs: List[float]
    ) -> None:
        """Update a document's cluster assignment metadata after GMM fitting."""
        result = self.collection.get(ids=[doc_id], include=["metadatas"])
        if not result["metadatas"]:
            logger.warning(f"Document {doc_id} not found for metadata update")
            return

        existing_metadata = result["metadatas"][0]
        existing_metadata["dominant_cluster"] = dominant_cluster
        existing_metadata["cluster_probs"] = json.dumps(cluster_probs)
        self.collection.update(ids=[doc_id], metadatas=[existing_metadata])

    def is_empty(self) -> bool:
        return self.collection.count() == 0

    def count(self) -> int:
        return self.collection.count()