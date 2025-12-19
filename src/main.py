from pca_strategy import get_price_data, compute_log_returns, zscore_normalize, compute_pca
from signal_modeling import generate_reversion_signals
from backtest_engine import run_backtest
from optimization import optimize_thresholds

def main():
    tickers = ["AAPL", "MSFT", "GOOGL", "AMZN", "META"]
    start_date = "2024-01-01"
    end_date = "2025-01-01"

    # Download prices
    prices = get_price_data(tickers, start_date, end_date)

    # Compute log returns
    log_returns = compute_log_returns(prices)

    # Normalize returns (z-score)
    normalized = zscore_normalize(log_returns)

    # Run PCA
    pca, eigenvectors, explained_var = compute_pca(normalized)

    # Output results
    print("Explained Variance:", explained_var)
    print("First Component Weights:", eigenvectors[0])

    # Project returns onto PC1 (first component)
    pc1_scores = normalized @ eigenvectors[0]

    # Optimize thresholds
    best_params = optimize_thresholds(
        pc1_scores,
        pc1_scores,
        entry_range=[0.5, 1.0, 1.5],
        exit_range=[0.1, 0.2, 0.3],
        generate_signals=generate_reversion_signals,
        backtest_fn=run_backtest
    )

    print("Best Parameters:", best_params)

    # Generate final signals
    signals = generate_reversion_signals(pc1_scores, best_params['entry_z'], best_params['exit_z'])

    # Run final backtest
    results = run_backtest(signals, pc1_scores)

    # Output performance
    print(results.tail())
    print("Final Sharpe Ratio:", results['Strategy_Return'].mean() / results['Strategy_Return'].std() * (252 ** 0.5))

if __name__ == "__main__":
    main()
