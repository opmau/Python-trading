"""
MA Crossover Backtest — vectorized research harness
===================================================

A compact, dependency-light backtesting engine for a moving-average
crossover strategy. Built to be read as much as run: every step is
explicit, there is no look-ahead, costs are modelled, and the output is a
full performance report plus an equity / drawdown chart.

This is the *research* half of a research-to-deployment example. The same
strategy is implemented as a MetaTrader 5 indicator (MA_Crossover_Signal.mq5)
and as an executing Expert Advisor (MA_Crossover_EA.mq5).

Data
----
By default the script generates seeded synthetic prices so it runs anywhere
with no network or data files. To backtest real data instead:

    python ma_crossover_backtest.py --source csv --csv EURUSD_D1.csv
    python ma_crossover_backtest.py --source yfinance --symbol SPY

The CSV loader expects a 'date' column and a 'close' column (case-insensitive).

Usage
-----
    python ma_crossover_backtest.py                 # synthetic demo
    python ma_crossover_backtest.py --fast 20 --slow 100 --cost-bps 2
    python ma_crossover_backtest.py --allow-short   # long/short instead of long/flat

Note
----
The strategy is an illustrative engineering demo, not a profitable system.
The point is the harness: clean signals, honest accounting, real metrics.

Author: <your name>
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

import numpy as np
import pandas as pd

PERIODS_PER_YEAR = 252  # daily bars


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def synthetic_prices(n: int = 1600, seed: int = 7) -> pd.DataFrame:
    """Seeded geometric-Brownian-motion prices with a few regime shifts,
    so a trend-following strategy has something to win and lose on."""
    rng = np.random.default_rng(seed)
    # (annual drift, annual vol) regimes: bull, chop, sustained bear, recovery.
    # Trend-dominated on purpose: a trend follower is designed to ride the bull
    # and sit flat through the bear, so this is the regime mix that demonstrates
    # the strategy's intended behaviour (and its whipsaw cost in the chop).
    regimes = [(0.28, 0.11), (0.05, 0.14), (-0.22, 0.16), (0.25, 0.12)]
    seg = n // len(regimes)
    mu = np.concatenate([np.full(seg, m) for m, _ in regimes])
    sig = np.concatenate([np.full(seg, s) for _, s in regimes])
    mu = np.resize(mu, n)
    sig = np.resize(sig, n)

    dt = 1.0 / PERIODS_PER_YEAR
    shocks = rng.standard_normal(n)
    log_ret = (mu - 0.5 * sig**2) * dt + sig * np.sqrt(dt) * shocks
    close = 100.0 * np.exp(np.cumsum(log_ret))

    idx = pd.bdate_range("2019-01-01", periods=n)
    return pd.DataFrame({"close": close}, index=idx)


def csv_prices(path: str) -> pd.DataFrame:
    raw = pd.read_csv(path)
    cols = {c.lower(): c for c in raw.columns}
    date_col = cols.get("date") or cols.get("time") or cols.get("datetime")
    close_col = cols.get("close") or cols.get("adj close") or cols.get("price")
    if date_col is None or close_col is None:
        raise ValueError("CSV needs a date column and a close column.")
    out = raw[[date_col, close_col]].copy()
    out.columns = ["date", "close"]
    out["date"] = pd.to_datetime(out["date"])
    return out.set_index("date").sort_index()


def yfinance_prices(symbol: str, period: str = "5y") -> pd.DataFrame:
    import yfinance as yf  # imported lazily so the synthetic path needs no install

    df = yf.download(symbol, period=period, interval="1d",
                     progress=False, auto_adjust=True)
    if df.empty:
        raise RuntimeError(f"No data returned for {symbol}.")
    close = df["Close"]
    if isinstance(close, pd.DataFrame):  # yfinance can return a MultiIndex frame
        close = close.iloc[:, 0]
    return pd.DataFrame({"close": close.values}, index=df.index)


def load_prices(args: argparse.Namespace) -> pd.DataFrame:
    if args.source == "csv":
        return csv_prices(args.csv)
    if args.source == "yfinance":
        return yfinance_prices(args.symbol)
    return synthetic_prices(seed=args.seed)


# --------------------------------------------------------------------------- #
# Strategy + backtest
# --------------------------------------------------------------------------- #
def generate_signal(close: pd.Series, fast: int, slow: int,
                    allow_short: bool) -> pd.Series:
    """+1 when the fast SMA is above the slow SMA, else 0 (or -1 if shorting).
    Signals are generated on the close and traded on the *next* bar."""
    fast_ma = close.rolling(fast).mean()
    slow_ma = close.rolling(slow).mean()
    raw = np.where(fast_ma > slow_ma, 1.0, -1.0 if allow_short else 0.0)
    return pd.Series(raw, index=close.index)


@dataclass
class BacktestResult:
    prices: pd.DataFrame
    equity: pd.Series
    benchmark: pd.Series
    strat_returns: pd.Series
    position: pd.Series
    trades: pd.DataFrame


def run_backtest(close: pd.Series, fast: int, slow: int,
                 cost_bps: float, allow_short: bool) -> BacktestResult:
    signal = generate_signal(close, fast, slow, allow_short)
    position = signal.shift(1).fillna(0.0)          # no look-ahead

    asset_ret = close.pct_change().fillna(0.0)
    turnover = position.diff().abs().fillna(0.0)
    cost = turnover * (cost_bps / 1e4)
    strat_ret = position * asset_ret - cost

    equity = (1.0 + strat_ret).cumprod()
    benchmark = (1.0 + asset_ret).cumprod()
    trades = extract_trades(close.index, position, strat_ret)

    return BacktestResult(
        prices=close.to_frame("close"),
        equity=equity, benchmark=benchmark,
        strat_returns=strat_ret, position=position, trades=trades,
    )


def extract_trades(index: pd.Index, position: pd.Series,
                   strat_ret: pd.Series) -> pd.DataFrame:
    """Collapse the bar-by-bar position into discrete trades and compound the
    strategy return over each holding period."""
    pos = position.values
    records = []
    in_trade = False
    entry_i = 0
    entry_dir = 0.0
    for i in range(len(pos)):
        if not in_trade and pos[i] != 0.0:
            in_trade, entry_i, entry_dir = True, i, pos[i]
        elif in_trade and (pos[i] != entry_dir):
            ret = (1.0 + strat_ret.iloc[entry_i:i]).prod() - 1.0
            records.append((index[entry_i], index[i], entry_dir, ret))
            if pos[i] != 0.0:                       # flipped straight to opposite side
                in_trade, entry_i, entry_dir = True, i, pos[i]
            else:
                in_trade = False
    if in_trade:
        ret = (1.0 + strat_ret.iloc[entry_i:]).prod() - 1.0
        records.append((index[entry_i], index[-1], entry_dir, ret))

    return pd.DataFrame(records,
                        columns=["entry", "exit", "direction", "return"])


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def compute_metrics(res: BacktestResult) -> dict:
    r = res.strat_returns
    equity = res.equity
    n = len(r)
    ann = PERIODS_PER_YEAR

    total_return = equity.iloc[-1] - 1.0
    cagr = equity.iloc[-1] ** (ann / n) - 1.0 if n else np.nan
    vol = r.std() * np.sqrt(ann)
    sharpe = (r.mean() / r.std() * np.sqrt(ann)) if r.std() > 0 else np.nan

    downside = r[r < 0].std()
    sortino = (r.mean() / downside * np.sqrt(ann)) if downside > 0 else np.nan

    drawdown = equity / equity.cummax() - 1.0
    max_dd = drawdown.min()
    calmar = (cagr / abs(max_dd)) if max_dd < 0 else np.nan

    tr = res.trades["return"]
    wins, losses = tr[tr > 0], tr[tr < 0]
    win_rate = len(wins) / len(tr) if len(tr) else np.nan
    profit_factor = wins.sum() / abs(losses.sum()) if losses.sum() != 0 else np.nan
    exposure = (res.position != 0).mean()

    return {
        "Total return": f"{total_return:6.1%}",
        "CAGR": f"{cagr:6.1%}",
        "Ann. volatility": f"{vol:6.1%}",
        "Sharpe": f"{sharpe:6.2f}",
        "Sortino": f"{sortino:6.2f}",
        "Max drawdown": f"{max_dd:6.1%}",
        "Calmar": f"{calmar:6.2f}",
        "Trades": f"{len(tr):6d}",
        "Win rate": f"{win_rate:6.1%}",
        "Profit factor": f"{profit_factor:6.2f}",
        "Time in market": f"{exposure:6.1%}",
    }


def print_report(metrics: dict, args: argparse.Namespace) -> None:
    print("\n" + "=" * 44)
    print(f" MA Crossover Backtest  (fast={args.fast}, slow={args.slow})")
    print(f" Source: {args.source}   Costs: {args.cost_bps} bps/turn")
    print("=" * 44)
    for k, v in metrics.items():
        print(f" {k:<18}{v}")
    print("=" * 44)


# --------------------------------------------------------------------------- #
# Plot
# --------------------------------------------------------------------------- #
def plot(res: BacktestResult, args: argparse.Namespace, path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    drawdown = res.equity / res.equity.cummax() - 1.0
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(11, 7), sharex=True,
        gridspec_kw={"height_ratios": [3, 1]})

    ax1.plot(res.equity.index, res.equity, label="MA crossover", lw=1.6)
    ax1.plot(res.benchmark.index, res.benchmark, label="Buy & hold",
             lw=1.2, alpha=0.7)
    ax1.set_ylabel("Growth of $1")
    ax1.set_title(f"MA Crossover  —  fast {args.fast} / slow {args.slow}  "
                  f"({args.source} data, {args.cost_bps}bps costs)")
    ax1.legend(loc="upper left")
    ax1.grid(alpha=0.3)

    ax2.fill_between(drawdown.index, drawdown, 0, color="crimson", alpha=0.4)
    ax2.set_ylabel("Drawdown")
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=120)
    print(f"\nChart written to {path}")


# --------------------------------------------------------------------------- #
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Vectorized MA-crossover backtest.")
    p.add_argument("--source", choices=["synthetic", "csv", "yfinance"],
                   default="synthetic")
    p.add_argument("--csv", default=None, help="CSV path when --source csv")
    p.add_argument("--symbol", default="SPY", help="ticker when --source yfinance")
    p.add_argument("--fast", type=int, default=20)
    p.add_argument("--slow", type=int, default=100)
    p.add_argument("--cost-bps", type=float, default=2.0,
                   help="per-side cost in basis points of turnover")
    p.add_argument("--allow-short", action="store_true")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--plot", default="equity_curve.png")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    prices = load_prices(args)
    res = run_backtest(prices["close"], args.fast, args.slow,
                       args.cost_bps, args.allow_short)
    metrics = compute_metrics(res)
    print_report(metrics, args)
    if args.plot:
        plot(res, args, args.plot)


if __name__ == "__main__":
    main()
