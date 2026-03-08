"""Centralized configuration loaded from environment variables."""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()


class Settings:
    """Application settings with environment variable overrides."""

    SIMILARITY_THRESHOLD: float = float(os.getenv("SIMILARITY_THRESHOLD", "0.85"))
    MODEL_NAME: str = os.getenv("MODEL_NAME", "all-MiniLM-L6-v2")
    CHROMA_PERSIST_DIR: str = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
    COLLECTION_NAME: str = os.getenv("COLLECTION_NAME", "newsgroups")
    SAVED_MODELS_DIR: str = os.getenv("SAVED_MODELS_DIR", "./saved_models")
    MIN_DOCUMENT_WORDS: int = int(os.getenv("MIN_DOCUMENT_WORDS", "50"))
    TOP_K_RESULTS: int = int(os.getenv("TOP_K_RESULTS", "5"))
    GMM_CLUSTER_MIN: int = int(os.getenv("GMM_CLUSTER_MIN", "8"))
    GMM_CLUSTER_MAX: int = int(os.getenv("GMM_CLUSTER_MAX", "30"))
    PCA_COMPONENTS: int = int(os.getenv("PCA_COMPONENTS", "50"))
    EMBEDDING_BATCH_SIZE: int = int(os.getenv("EMBEDDING_BATCH_SIZE", "64"))

    @property
    def GMM_MODEL_PATH(self) -> Path:
        return Path(self.SAVED_MODELS_DIR) / "gmm_model.pkl"

    @property
    def PCA_MODEL_PATH(self) -> Path:
        return Path(self.SAVED_MODELS_DIR) / "pca_model.pkl"

    @property
    def CLUSTER_PROBS_PATH(self) -> Path:
        return Path(self.SAVED_MODELS_DIR) / "cluster_probs.npy"


settings = Settings()