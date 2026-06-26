"""
Kalman-Filter Pairs Trading - Python backtest
=============================================

Ported from the Zorro lite-C strategy RobotWealth_Kalman_Pairs.c.

The original offloads the Kalman step to an R script (kalman.R). This version
implements the filter natively in NumPy using the Chan / Robot Wealth
state-space formulation, so it has no R dependency.

Idea
----
Two cointegrated assets (the source uses the silver ETF SIVR vs spot XAG/USD).
A Kalman filter tracks a time-varying hedge ratio beta_t in the observation
model  y_t = beta_t * x_t + e_t.  The one-step forecast error e_t is the
spread; we trade its mean-reversion via a z-score.

Data
----
Default is a seeded synthetic cointegrated pair with a drifting true hedge
ratio. For real data:
    python kalman_pairs_backtest.py --source csv --csv pair.csv
    # CSV: a 'date' column plus two price columns (y first, x second)

Note: illustrative engineering demo, not alpha.
Author: <your name>
"""
from __future__ import annotations
import argparse
from dataclasses import dataclass
import numpy as np
import pandas as pd

PERIODS_PER_YEAR = 252


def kalman_hedge_ratio(y, x, delta=1e-3, Ve=1e3):
    """Time-varying hedge ratio for y_t = beta_t*x_t + e_t.
    Returns (beta, e, Q). delta sets how fast beta moves (Vw=delta/(1-delta));
    Ve is observation noise, scaled up for price-level data so the state
    covariance does not collapse (K*x -> 1)."""
    n = len(y)
    beta = np.zeros(n); e = np.zeros(n); Q = np.zeros(n)
    Vw = delta / (1.0 - delta)
    b = 0.0; P = 1.0
    for t in range(n):
        P_pred = P + Vw
        e[t] = y[t] - x[t] * b
        Q[t] = x[t] * x[t] * P_pred + Ve
        K = P_pred * x[t] / Q[t]
        b = b + K * e[t]
        P = (1.0 - K * x[t]) * P_pred
        beta[t] = b
    return beta, e, Q


def synthetic_pair(n=1500, seed=11):
    """Cointegrated pair: a slowly drifting true hedge ratio + a mean-reverting
    (OU) residual, which is what the strategy harvests."""
    rng = np.random.default_rng(seed)
    x = 100.0 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    t = np.arange(n)
    beta_true = 1.0 + 0.05 * np.sin(2 * np.pi * t / n * 2.0)
    u = np.zeros(n); phi, sigma_u = 0.90, 1.5
    for k in range(1, n):
        u[k] = phi * u[k - 1] + rng.normal(0, sigma_u)
    y = beta_true * x + u
    idx = pd.bdate_range("2019-01-01", periods=n)
    return pd.DataFrame({"y": y, "x": x}, index=idx)


def csv_pair(path):
    raw = pd.read_csv(path)
    cols = {c.lower(): c for c in raw.columns}
    date_col = cols.get("date") or cols.get("time") or cols.get("datetime")
    price_cols = [c for c in raw.columns if c != date_col]
    if date_col is None or len(price_cols) < 2:
        raise ValueError("CSV needs a date column and two price columns (y, x).")
    out = raw[[date_col, price_cols[0], price_cols[1]]].copy()
    out.columns = ["date", "y", "x"]
    out["date"] = pd.to_datetime(out["date"])
    return out.set_index("date").sort_index()


def load_pair(args):
    if args.source == "csv":
        return csv_pair(args.csv)
    return synthetic_pair(seed=args.seed)


@dataclass
class Result:
    df: pd.DataFrame
    equity: pd.Series
    returns: pd.Series
    zscore: pd.Series
    position: pd.Series
    trades: pd.DataFrame


def backtest(df, delta, Ve, entry_z, exit_z, warmup, cost_bps):
    y = df["y"].to_numpy(); x = df["x"].to_numpy()
    beta, e, Q = kalman_hedge_ratio(y, x, delta, Ve)
    # Scale-robust signal: empirical rolling z-score of the Kalman spread e.
    # (Source uses sqrt(Q); an empirical rolling sigma is more robust to Ve.)
    es = pd.Series(e)
    z = ((es - es.rolling(warmup).mean()) / es.rolling(warmup).std()).to_numpy()
    z = np.nan_to_num(z, nan=0.0)

    n = len(y); pos = np.zeros(n); state = 0
    for t in range(warmup, n):
        if state == 0:
            if z[t] < -entry_z: state = +1
            elif z[t] > entry_z: state = -1
        elif state == +1 and z[t] >= -exit_z: state = 0
        elif state == -1 and z[t] <= exit_z: state = 0
        pos[t] = state

    dy = np.diff(y, prepend=y[0]); dx = np.diff(x, prepend=x[0])
    beta_lag = np.roll(beta, 1); beta_lag[0] = beta[0]
    pos_lag = np.roll(pos, 1); pos_lag[0] = 0.0
    dspread = dy - beta_lag * dx
    gross = np.abs(y) + np.abs(beta_lag) * np.abs(x)
    pnl = pos_lag * dspread
    turnover = np.abs(np.diff(pos, prepend=0.0))
    cost = turnover * (cost_bps / 1e4) * gross
    ret = (pnl - cost) / np.where(gross != 0, gross, 1.0)

    equity = pd.Series((1.0 + ret).cumprod(), index=df.index)
    out = df.copy()
    out["beta"], out["e"], out["Q"], out["z"] = beta, e, Q, z
    trades = extract_trades(df.index, pos, ret)
    return Result(out, equity, pd.Series(ret, index=df.index),
                  pd.Series(z, index=df.index), pd.Series(pos, index=df.index),
                  trades)


def extract_trades(index, pos, ret):
    records, in_trade, entry_i, side = [], False, 0, 0.0
    for i in range(len(pos)):
        if not in_trade and pos[i] != 0.0:
            in_trade, entry_i, side = True, i, pos[i]
        elif in_trade and pos[i] != side:
            records.append((index[entry_i], index[i], side,
                            float(np.prod(1.0 + ret[entry_i:i]) - 1.0)))
            if pos[i] != 0.0: entry_i, side = i, pos[i]
            else: in_trade = False
    if in_trade:
        records.append((index[entry_i], index[-1], side,
                        float(np.prod(1.0 + ret[entry_i:]) - 1.0)))
    return pd.DataFrame(records, columns=["entry", "exit", "side", "return"])


def metrics(res):
    r = res.returns; eq = res.equity; n = len(r); ann = PERIODS_PER_YEAR
    total = eq.iloc[-1] - 1.0
    cagr = eq.iloc[-1] ** (ann / n) - 1.0
    sharpe = r.mean() / r.std() * np.sqrt(ann) if r.std() > 0 else np.nan
    dd = (eq / eq.cummax() - 1.0).min()
    tr = res.trades["return"]
    win = (tr > 0).mean() if len(tr) else np.nan
    pf = tr[tr > 0].sum() / abs(tr[tr < 0].sum()) if (tr < 0).any() else np.nan
    return {"Total return": f"{total:7.1%}", "CAGR": f"{cagr:7.1%}",
            "Sharpe": f"{sharpe:7.2f}", "Max drawdown": f"{dd:7.1%}",
            "Trades": f"{len(tr):7d}", "Win rate": f"{win:7.1%}",
            "Profit factor": f"{pf:7.2f}",
            "Time in market": f"{(res.position != 0).mean():7.1%}"}


def report(m, args):
    print("\n" + "=" * 46)
    print(f" Kalman Pairs Backtest  (delta={args.delta}, entry={args.entry_z})")
    print(f" Source: {args.source}   Costs: {args.cost_bps} bps")
    print("=" * 46)
    for k, v in m.items():
        print(f" {k:<18}{v}")
    print("=" * 46)


def plot(res, args, path):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(11, 9), sharex=True,
                                        gridspec_kw={"height_ratios": [2, 2, 2]})
    ax1.plot(res.df.index, res.df["beta"], color="purple", lw=1.3)
    ax1.set_ylabel("Kalman beta")
    ax1.set_title("Kalman-Filter Pairs Trading (synthetic cointegrated pair)")
    ax1.grid(alpha=0.3)
    ax2.plot(res.zscore.index, res.zscore, color="steelblue", lw=0.9)
    ax2.axhline(args.entry_z, color="grey", ls="--", lw=0.8)
    ax2.axhline(-args.entry_z, color="grey", ls="--", lw=0.8)
    ax2.axhline(0, color="black", lw=0.6)
    ax2.set_ylabel("Spread z-score"); ax2.grid(alpha=0.3)
    ax3.plot(res.equity.index, res.equity, color="seagreen", lw=1.6)
    ax3.set_ylabel("Growth of $1"); ax3.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(path, dpi=120)
    print(f"\nChart written to {path}")


def parse_args():
    p = argparse.ArgumentParser(description="Kalman-filter pairs backtest.")
    p.add_argument("--source", choices=["synthetic", "csv"], default="synthetic")
    p.add_argument("--csv", default=None)
    p.add_argument("--delta", type=float, default=1e-3)
    p.add_argument("--Ve", type=float, default=1e3)
    p.add_argument("--entry-z", type=float, default=2.0)
    p.add_argument("--exit-z", type=float, default=0.0)
    p.add_argument("--warmup", type=int, default=60)
    p.add_argument("--cost-bps", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--plot", default="kalman_pairs.png")
    return p.parse_args()


def main():
    args = parse_args()
    df = load_pair(args)
    res = backtest(df, args.delta, args.Ve, args.entry_z, args.exit_z,
                   args.warmup, args.cost_bps)
    report(metrics(res), args)
    if args.plot:
        plot(res, args, args.plot)


if __name__ == "__main__":
    main()
