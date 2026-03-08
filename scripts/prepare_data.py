"""
Data preparation pipeline.

Loads 20 Newsgroups dataset, cleans documents, generates L2 normalized
embeddings, and stores everything in ChromaDB.
"""

import json
import logging
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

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


def load_dataset() -> Tuple[List[str], List[str]]:
    """Load complete 20 Newsgroups dataset. Returns (texts, labels)."""
    logger.info("Loading 20 Newsgroups dataset...")
    from sklearn.datasets import fetch_20newsgroups

    dataset = fetch_20newsgroups(subset="all", remove=(), shuffle=False)
    texts = dataset.data
    labels = [dataset.target_names[idx] for idx in dataset.target]

    logger.info(f"Dataset loaded: {len(texts)} documents across {len(set(labels))} categories")
    return texts, labels


def clean_document(text: str) -> str:
    """Remove email headers, quoted replies, normalize whitespace, lowercase."""
    lines = text.split("\n")
    cleaned_lines = []

    for line in lines:
        stripped = line.strip()
        if re.match(
            r"^(From|Subject|Lines|Organization|Message-ID|"
            r"NNTP-Posting-Host|X-Newsreader|References|"
            r"Date|Path|Newsgroups|Reply-To|Distribution|"
            r"Summary|Keywords|Approved):",
            stripped, re.IGNORECASE,
        ):
            continue
        if stripped.startswith(">"):
            continue
        if stripped:
            cleaned_lines.append(stripped)

    cleaned = " ".join(cleaned_lines)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned.lower()


def filter_documents(
    texts: List[str], labels: List[str],
    min_words: int = settings.MIN_DOCUMENT_WORDS,
) -> Tuple[List[str], List[str]]:
    """Drop documents shorter than min_words."""
    filtered_texts, filtered_labels, dropped = [], [], 0
    for text, label in zip(texts, labels):
        if len(text.split()) >= min_words:
            filtered_texts.append(text)
            filtered_labels.append(label)
        else:
            dropped += 1

    logger.info(f"Filtering complete: kept {len(filtered_texts)}, dropped {dropped} (< {min_words} words)")
    return filtered_texts, filtered_labels


def build_metadata(doc_ids: List[str], texts: List[str], labels: List[str]) -> List[Dict]:
    """Build ChromaDB metadata dicts with placeholder cluster fields."""
    return [
        {
            "doc_id": doc_id,
            "original_text": text[:500],
            "newsgroup_label": label,
            "dominant_cluster": -1,
            "cluster_probs": json.dumps([]),
        }
        for doc_id, text, label in zip(doc_ids, texts, labels)
    ]


def main() -> None:
    logger.info("=" * 60)
    logger.info("Starting data preparation pipeline")
    logger.info("=" * 60)

    os.makedirs(settings.CHROMA_PERSIST_DIR, exist_ok=True)
    os.makedirs(settings.SAVED_MODELS_DIR, exist_ok=True)

    raw_texts, labels = load_dataset()

    logger.info("Cleaning documents...")
    cleaned_texts = [clean_document(text) for text in raw_texts]
    logger.info(f"Cleaning complete: {len(cleaned_texts)} documents")

    filtered_texts, filtered_labels = filter_documents(cleaned_texts, labels)
    doc_ids = [f"doc_{idx:06d}" for idx in range(len(filtered_texts))]

    embedder = Embedder(model_name=settings.MODEL_NAME)
    embeddings = embedder.embed_batch(texts=filtered_texts, batch_size=settings.EMBEDDING_BATCH_SIZE)
    logger.info(f"Embeddings generated: shape={embeddings.shape}")

    metadatas = build_metadata(doc_ids, filtered_texts, filtered_labels)

    chroma = ChromaStore(
        persist_dir=settings.CHROMA_PERSIST_DIR,
        collection_name=settings.COLLECTION_NAME,
    )

    if not chroma.is_empty():
        logger.warning(f"ChromaDB already contains {chroma.count()} documents. Skipping insertion.")
    else:
        chroma.add_documents(ids=doc_ids, texts=filtered_texts, embeddings=embeddings, metadatas=metadatas)
        logger.info(f"ChromaDB populated: {chroma.count()} documents")

    embeddings_path = Path(settings.SAVED_MODELS_DIR) / "embeddings.npy"
    doc_ids_path = Path(settings.SAVED_MODELS_DIR) / "doc_ids.npy"
    np.save(str(embeddings_path), embeddings)
    np.save(str(doc_ids_path), np.array(doc_ids))

    logger.info("=" * 60)
    logger.info(f"Data preparation complete — {chroma.count()} documents stored")
    logger.info("Next step: python scripts/run_clustering.py")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()