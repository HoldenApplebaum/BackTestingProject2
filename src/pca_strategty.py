import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

def compute_pca(normalized_returns: pd.DataFrame, n_components: int = None):
    """
    Applies PCA to normalized asset returns.

    Args:
        normalized_returns (pd.DataFrame): Z-scored returns of assets
        n_components (int): Number of PCA components (optional)

    Returns:
        pca (PCA object), eigenvectors (np.ndarray), explained_variance (np.ndarray)
    """
    pca = PCA(n_components=n_components)
    pca.fit(normalized_returns)

    eigenvectors = pca.components_
    explained_variance = pca.explained_variance_ratio_

    return pca, eigenvectors, explained_variance
