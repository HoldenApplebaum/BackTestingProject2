# signal_modeling.py
import pandas as pd

def generate_reversion_signals(pca_scores, entry_z=1.0, exit_z=0.2):
    """
    Generate long/short signals based on z-score reversion logic.

    Parameters:
        pca_scores (pd.Series): Time series of PC1 scores
        entry_z (float): z-score threshold to enter a position
        exit_z (float): threshold to exit position

    Returns:
        pd.Series: Trading signals (1 = long, -1 = short, 0 = no position)
    """
    zscore = (pca_scores - pca_scores.rolling(20).mean()) / pca_scores.rolling(20).std()
    signal = pd.Series(index=zscore.index, dtype=float)

    signal[(zscore > entry_z)] = -1  # short
    signal[(zscore < -entry_z)] = 1  # long
    signal[(zscore.abs() < exit_z)] = 0  # exit

    signal = signal.ffill().fillna(0)
    return signal
