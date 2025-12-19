# optimization.py
import numpy as np

def optimize_thresholds(pca_scores, returns, entry_range, exit_range, generate_signals, backtest_fn):
    """
    Grid search over thresholds to maximize Sharpe ratio.

    Returns:
        dict: best entry/exit thresholds and Sharpe ratio
    """
    best_sharpe = -np.inf
    best_params = {}

    for entry_z in entry_range:
        for exit_z in exit_range:
            signals = generate_signals(pca_scores, entry_z, exit_z)
            results = backtest_fn(signals, returns)

            daily_returns = results['Strategy_Return']
            sharpe = daily_returns.mean() / daily_returns.std() * np.sqrt(252)

            if sharpe > best_sharpe:
                best_sharpe = sharpe
                best_params = {'entry_z': entry_z, 'exit_z': exit_z, 'sharpe': sharpe}

    return best_params
