import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
import yfinance as yf

def get_price_data(tickers, start, end):
    data = yf.download(tickers, start=start, end=end, auto_adjust=False)
    if isinstance(data.columns, pd.MultiIndex):
        data = data['Adj Close']  # Get the 'Adj Close' level across all tickers
    return data


def compute_log_returns(prices):
    return np.log(prices / prices.shift(1)).dropna()

def zscore_normalize(returns):
    return (returns - returns.mean()) / returns.std() #x-mu/sigmasquared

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
