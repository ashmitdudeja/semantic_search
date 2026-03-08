"""GMM fuzzy clustering with PCA dimensionality reduction."""

import logging
import os
from pathlib import Path
from typing import Dict, Optional, Tuple

import joblib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture

from app.config import settings

logger = logging.getLogger(__name__)


class GMMClustering:
    """
    Fuzzy clustering using PCA + Gaussian Mixture Models.

    Pipeline: raw embeddings (384-dim) → PCA (50-dim) → GMM soft assignment.
    """

    def __init__(self) -> None:
        self.pca: Optional[PCA] = None
        self.gmm: Optional[GaussianMixture] = None
        self.n_clusters: int = 0
        self.is_fitted: bool = False

    def _reduce_dimensions(self, embeddings: np.ndarray) -> np.ndarray:
        """Apply fitted PCA to reduce embedding dimensions."""
        if self.pca is None:
            raise RuntimeError("PCA model not fitted. Call fit() or load_models() first.")
        return self.pca.transform(embeddings)

    def find_optimal_clusters(
        self,
        embeddings: np.ndarray,
        cluster_min: int = settings.GMM_CLUSTER_MIN,
        cluster_max: int = settings.GMM_CLUSTER_MAX,
    ) -> Tuple[int, Dict[int, float]]:
        """Find optimal cluster count using BIC minimization."""
        logger.info(f"Testing cluster counts from {cluster_min} to {cluster_max} using BIC")

        bic_scores: Dict[int, float] = {}
        best_k = cluster_min
        best_bic = float("inf")

        for k in range(cluster_min, cluster_max + 1):
            logger.info(f"Fitting GMM with k={k} clusters")
            gmm = GaussianMixture(
                n_components=k, covariance_type="full",
                random_state=42, max_iter=100, n_init=3,
            )
            gmm.fit(embeddings)

            bic = gmm.bic(embeddings)
            bic_scores[k] = float(bic)
            logger.info(f"k={k}: BIC={bic:.2f}")

            if bic < best_bic:
                best_bic = bic
                best_k = k

        logger.info(f"Optimal cluster count: {best_k} (BIC={best_bic:.2f})")
        return best_k, bic_scores

    def fit(
        self,
        embeddings: np.ndarray,
        n_components: int = settings.PCA_COMPONENTS,
    ) -> Dict[int, float]:
        """Fit PCA → BIC search → final GMM on corpus embeddings."""
        logger.info(f"Fitting PCA: {embeddings.shape[1]} → {n_components} dimensions")

        self.pca = PCA(n_components=n_components, random_state=42)
        reduced = self.pca.fit_transform(embeddings)

        explained = self.pca.explained_variance_ratio_.sum()
        logger.info(f"PCA fitted. Explained variance: {explained:.3f}")

        optimal_k, bic_scores = self.find_optimal_clusters(reduced)

        logger.info(f"Fitting final GMM with {optimal_k} clusters")
        self.gmm = GaussianMixture(
            n_components=optimal_k, covariance_type="full",
            random_state=42, max_iter=100, n_init=3,
        )
        self.gmm.fit(reduced)
        self.n_clusters = optimal_k
        self.is_fitted = True

        logger.info(f"GMM fitted successfully with {self.n_clusters} clusters")
        return bic_scores

    def predict_proba(self, embeddings: np.ndarray) -> np.ndarray:
        """Return soft cluster probabilities for each embedding."""
        if not self.is_fitted:
            raise RuntimeError("Models not fitted. Call fit() or load_models() first.")
        reduced = self._reduce_dimensions(embeddings)
        return self.gmm.predict_proba(reduced)

    def predict_single(self, embedding: np.ndarray) -> np.ndarray:
        """Return cluster probability distribution for a single embedding."""
        if not self.is_fitted:
            raise RuntimeError("Models not fitted. Call fit() or load_models() first.")
        reduced = self.pca.transform(embedding.reshape(1, -1))
        return self.gmm.predict_proba(reduced).squeeze()

    def save_models(self, saved_models_dir: str = settings.SAVED_MODELS_DIR) -> None:
        """Persist PCA and GMM models to disk."""
        if not self.is_fitted:
            raise RuntimeError("Cannot save unfitted models. Call fit() first.")
        os.makedirs(saved_models_dir, exist_ok=True)

        pca_path = Path(saved_models_dir) / "pca_model.pkl"
        gmm_path = Path(saved_models_dir) / "gmm_model.pkl"

        joblib.dump(self.pca, pca_path)
        logger.info(f"PCA model saved to: {pca_path}")
        joblib.dump(self.gmm, gmm_path)
        logger.info(f"GMM model saved to: {gmm_path}")

    def load_models(self, saved_models_dir: str = settings.SAVED_MODELS_DIR) -> None:
        """Load pre-trained PCA and GMM models from disk."""
        pca_path = Path(saved_models_dir) / "pca_model.pkl"
        gmm_path = Path(saved_models_dir) / "gmm_model.pkl"

        if not pca_path.exists():
            raise RuntimeError(f"PCA model not found at {pca_path}. Run scripts/run_clustering.py first.")
        if not gmm_path.exists():
            raise RuntimeError(f"GMM model not found at {gmm_path}. Run scripts/run_clustering.py first.")

        self.pca = joblib.load(pca_path)
        logger.info(f"PCA model loaded from: {pca_path}")
        self.gmm = joblib.load(gmm_path)
        self.n_clusters = self.gmm.n_components
        self.is_fitted = True
        logger.info(f"GMM model loaded from: {gmm_path} ({self.n_clusters} clusters)")