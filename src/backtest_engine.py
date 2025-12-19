# backtest_engine.py
import pandas as pd

def run_backtest(signals, returns):
    """
    Apply signals to returns and compute cumulative strategy performance.

    Parameters:
        signals (pd.Series): Long/short/flat trading signals
        returns (pd.Series): Next-period returns (aligned properly)

    Returns:
        pd.DataFrame: Contains daily strategy returns and cumulative PnL
    """
    future_returns = returns.shift(-1)
    strategy_returns = signals * future_returns
    cumulative = (1 + strategy_returns).cumprod()

    results = pd.DataFrame({
        'Strategy_Return': strategy_returns,
        'Cumulative_PnL': cumulative
    })
    return results
