"""
Start your own fund - LINC Python Workshops, final project (2026 edition).
Author: Elias Asp, LINC-STEM

This is your starting point. The structure is done for you: every function
has a name, a docstring and type hints. Your job is to write the bodies.
Replace each `raise NotImplementedError` with working code, one function
at a time, and run the file often:

    python fund_project.py

main() at the bottom calls everything in order. Part 1 works as soon as
the Part 1 functions are done; comment out Part 2 in main() until you get
there. All figures are saved in a folder called figures/.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf
from scipy.optimize import minimize
from yfinance import tickers

# Elliot, Emil and Deyan
# Apple, Microsoft, Nvidia, Johnson & Johnson, Exxon Mobil
FUND_NAME = "Emil, Elliot och Deyans fond"
TICKERS: list[str] = ["AAPL", "MSFT", "NVDA", "JNJ", "XOM"]
BENCHMARK = "SPY"    

START = "2019-01-01"
SPLIT = "2022-12-31"          
RISK_FREE = 0.02                 
N_PORTFOLIOS = 20000

HERE = Path(__file__).parent
FIG_DIR = HERE / "figures"
FALLBACK_CSV = HERE / "prices_sample.csv"


# ================================================================ helpers (done for you)
def save_figure(fig: plt.Figure, name: str) -> None:
    """Save a figure as figures/<name>.png and close it."""
    FIG_DIR.mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"{name}.png", dpi=150)
    plt.close(fig)


def max_drawdown(growth: pd.Series) -> float:
    """Largest fall from a previous peak, as a negative fraction (-0.35 = -35 %)."""
    return float((growth / growth.cummax() - 1).min())

# ================================================================ part 1 (after workshop 3)
def get_prices(tickers: list[str], start: str) -> pd.DataFrame:
    """Daily adjusted closes for the tickers, falling back to the CSV if the download fails."""
    try:
        prices = yf.download(tickers, start=start, auto_adjust=True, progress=False)["Close"]
        if prices.empty or prices.isna().all().any():  #hjälp av ai, problem med yfinanc
            raise ValueError("no data")
    except Exception:
        print("Download failed, using the CSV instead")
        prices = pd.read_csv(FALLBACK_CSV, index_col=0, parse_dates=True)

    for ticker in tickers:
        if ticker not in prices.columns:
            raise ValueError(f"{ticker} is missing")
    return prices[tickers] # Hint: your get_prices from workshop 3. yf.download(...)["Close"] inside try/except.
    # If it fails or comes back empty, read FALLBACK_CSV with index_col=0, parse_dates=True.
    # Check that every ticker you asked for is actually in the columns.



def clean_prices(prices: pd.DataFrame) -> pd.DataFrame:
    """Report missing values, forward-fill gaps, drop rows before every asset has a price."""
    print("Missing values per column:")
    print(prices.isna().sum())
    prices = prices.ffill()
    prices = prices.dropna()
    return prices


def plot_growth(prices: pd.DataFrame, benchmark: str) -> None:
    """Every asset normalised to 100 on the first day, benchmark drawn so it stands out."""
    # Hint: prices / prices.iloc[0] * 100. fig, ax = plt.subplots(). End with
    # save_figure(fig, "1_growth"). If one asset dwarfs the others, try ax.set_yscale("log").
    growth = prices / prices.iloc[0] * 100

    fig, ax = plt.subplots(figsize=(10, 6))
    for ticker in growth.columns:
        if ticker == benchmark:
            ax.plot(growth.index, growth[ticker], label=ticker, color="black", linewidth=3)
        else:
            ax.plot(growth.index, growth[ticker], label=ticker, linewidth=1.2)

    ax.set_yscale("log")
    ax.set_title("Growth of 100 invested on the first day")
    ax.set_xlabel("Date")
    ax.set_ylabel("Value (log scale, start = 100)")
    ax.legend()
    ax.grid(True)
    save_figure(fig, "1_growth")


def plot_rolling_volatility(prices: pd.DataFrame, window: int = 63) -> None:
    """Rolling volatility of daily returns, annualised with sqrt(252) trading days."""
    # Hint: .pct_change(), then .rolling(window).std() * np.sqrt(252).
    # Same idea as sqrt(12) for monthly data in workshop 4.
    daily_returns = prices.pct_change()
    rolling_vol = daily_returns.rolling(window).std() * np.sqrt(252)

    fig, ax = plt.subplots(figsize=(10, 6))
    for ticker in rolling_vol.columns:
        ax.plot(rolling_vol.index, rolling_vol[ticker] * 100, label=ticker)

    ax.set_title(f"Rolling {window}-day volatility (annualised)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Volatility (%)")
    ax.legend()
    ax.grid(True)
    save_figure(fig, "2_rolling_volatility")


def plot_correlation(monthly: pd.DataFrame) -> pd.DataFrame:
    """Heatmap of the correlation matrix of monthly returns. Returns the matrix."""
    # Hint: monthly.corr() and ax.imshow(corr, vmin=-1, vmax=1, cmap="RdBu_r").
    # Label the axes with the ticker names so the figure can be read on its own.
    corr = monthly.corr()

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(corr, vmin=-1, vmax=1, cmap="RdBu_r")
    fig.colorbar(im, ax=ax, label="Correlation")

    ax.set_xticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns)
    ax.set_yticks(range(len(corr.index)))
    ax.set_yticklabels(corr.index)

    for i in range(len(corr.index)):
        for j in range(len(corr.columns)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center")

    ax.set_title("Correlation of monthly returns")
    save_figure(fig, "3_correlation")
    return corr


# ================================================================ part 2 (after workshop 4)
def asset_table(monthly: pd.DataFrame, benchmark: str, rf: float) -> pd.DataFrame:
    """Annualised return, volatility, Sharpe ratio and beta for every column."""
    ann_return = monthly.mean() * 12
    ann_vol = monthly.std() * np.sqrt(12)
    sharpe = (ann_return - rf) / ann_vol
    beta = monthly.cov()[benchmark] / monthly[benchmark].var()

    return pd.DataFrame({
        "return": ann_return,
        "volatility": ann_vol,
        "sharpe": sharpe,
        "beta": beta,
    })


def portfolio_stats(weights: np.ndarray, mu: pd.Series, cov: pd.DataFrame) -> tuple[float, float]:
    """Annual expected return and volatility of a portfolio (mu and cov already annualised)."""
    # Hint: return is weights @ mu, variance is weights @ cov @ weights.
    ret = float(weights @ mu)
    vol = float(np.sqrt(weights @ cov @ weights))
    return ret, vol


def random_portfolios(mu: pd.Series, cov: pd.DataFrame, n: int, rf: float) -> pd.DataFrame:
    """n random long-only portfolios: return, volatility and Sharpe ratio of each."""
    # Hint: rng = np.random.default_rng(42); w = rng.random(len(mu)); w = w / w.sum().
    # Collect one dict per portfolio in a list, then pd.DataFrame(list_of_dicts).
    rng = np.random.default_rng(42)
    rows = []
    for _ in range(n):
        w = rng.random(len(mu))
        w = w / w.sum()
        ret, vol = portfolio_stats(w, mu, cov)
        rows.append({"return": ret, "volatility": vol, "sharpe": (ret - rf) / vol})
    return pd.DataFrame(rows)


def min_variance_weights(cov: pd.DataFrame) -> np.ndarray:
    """Long-only weights that minimise portfolio variance."""
    # Hint: scipy's minimize with x0 = equal weights, bounds=[(0, 1)] * n and
    # constraints={"type": "eq", "fun": lambda w: w.sum() - 1}. Return result.x.
    n = len(cov)
    x0 = np.full(n, 1 / n)
    bounds = [(0, 1)] * n
    constraints = {"type": "eq", "fun": lambda w: w.sum() - 1}

    result = minimize(lambda w: w @ cov @ w, x0, method="SLSQP",bounds=bounds, constraints=constraints)
    return result.x


def backtest(monthly: pd.DataFrame, weights: np.ndarray) -> pd.Series:
    """Monthly returns of a portfolio rebalanced to the same weights every month."""
    # Hint: one line. A DataFrame @ a weight vector gives one return per month.
    return monthly @ weights


def summarise(returns: pd.Series, rf: float) -> dict[str, float]:
    """Annualised return, volatility, Sharpe ratio and max drawdown of monthly returns."""
    # Hint: growth = (1 + returns).cumprod(), then use max_drawdown(growth).
    growth = (1 + returns).cumprod()
    ann_return = returns.mean() * 12
    ann_vol = returns.std() * np.sqrt(12)
    return {
        "return": ann_return,
        "volatility": ann_vol,
        "sharpe": (ann_return - rf) / ann_vol,
        "max_drawdown": max_drawdown(growth),
    }


def plot_frontier(cloud: pd.DataFrame, points: dict[str, tuple[float, float]]) -> None:
    """Random portfolios coloured by Sharpe ratio, with the chosen portfolios marked."""
    # Hint: ax.scatter(x, y, c=cloud["sharpe"]) and fig.colorbar(...). One extra
    # ax.scatter per entry in points, with label=... so the legend explains them.
    fig, ax = plt.subplots(figsize=(9, 6))
    sc = ax.scatter(cloud["volatility"], cloud["return"], c=cloud["sharpe"],
                    cmap="viridis", s=10)
    fig.colorbar(sc, ax=ax, label="Sharpe ratio")

    for name, (ret, vol) in points.items():
        ax.scatter(vol, ret, s=200, marker="*", edgecolors="black", label=name)

    ax.set_title("Random portfolios, training period 2019-2022")
    ax.set_xlabel("Volatility (annual)")
    ax.set_ylabel("Expected return (annual)")
    ax.legend()
    ax.grid(True)
    save_figure(fig, "4_frontier")


def plot_out_of_sample(strategies: dict[str, pd.Series]) -> None:
    """Growth of 100 after the split date for each strategy's monthly returns."""
    fig, ax = plt.subplots(figsize=(10, 6))
    for name, returns in strategies.items():
        growth = (1 + returns).cumprod() * 100
        ax.plot(growth.index, growth, label=name, linewidth=2)

    ax.set_title("Out-of-sample: growth of 100 from January 2023")
    ax.set_xlabel("Date")
    ax.set_ylabel("Value (start = 100)")
    ax.legend()
    ax.grid(True)
    save_figure(fig, "5_out_of_sample")


def plot_weights(weights: pd.Series) -> None:
    """Bar chart of the fund's weights, for the factsheet."""
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(weights.index, weights * 100)

    for i, value in enumerate(weights * 100):
        ax.text(i, value + 1, f"{value:.1f}%", ha="center")

    ax.set_title(f"{FUND_NAME}: portfolio weights")
    ax.set_xlabel("Asset")
    ax.set_ylabel("Weight (%)")
    save_figure(fig, "6_weights")


# ================================================================ main
def main() -> None:
    if not TICKERS:
        raise SystemExit("Fill in TICKERS at the top of the file first.")

    # ---- Part 1: know your assets
    prices = clean_prices(get_prices(TICKERS + [BENCHMARK], START))
    plot_growth(prices, BENCHMARK)
    plot_rolling_volatility(prices)
    monthly = prices.resample("ME").last().pct_change().dropna()
    corr = plot_correlation(monthly)
    print("Correlation of monthly returns:\n", corr.round(2), "\n")

    # ---- Part 2: build and test the fund
    print("Asset statistics, whole period:")
    print(asset_table(monthly, BENCHMARK, RISK_FREE).round(3), "\n")

    train = monthly.loc[:SPLIT, TICKERS]                   # used to choose the weights
    test = monthly.loc[monthly.index > SPLIT, TICKERS]     # never seen by the optimiser
    mu, cov = train.mean() * 12, train.cov() * 12

    cloud = random_portfolios(mu, cov, N_PORTFOLIOS, RISK_FREE)
    w_minvar = min_variance_weights(cov)
    w_equal = np.full(len(TICKERS), 1 / len(TICKERS))
    plot_frontier(cloud, {
        "Minimum variance": portfolio_stats(w_minvar, mu, cov),
        "Equal weight": portfolio_stats(w_equal, mu, cov),
    })

    weights = pd.Series(w_minvar, index=TICKERS)
    print("Fund weights (minimum variance), %:")
    print((weights * 100).round(1).to_string(), "\n")
    plot_weights(weights)

    strategies = {
        FUND_NAME: backtest(test, w_minvar),
        "Equal weight": backtest(test, w_equal),
        BENCHMARK: monthly.loc[test.index, BENCHMARK],
    }
    plot_out_of_sample(strategies)

    factsheet = pd.DataFrame({name: summarise(r, RISK_FREE) for name, r in strategies.items()})
    print(f"Factsheet, out-of-sample ({test.index[0]:%Y-%m} to {test.index[-1]:%Y-%m}):")
    print(factsheet.round(3))


if __name__ == "__main__":
    main()
