import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (7, 21, "int"),
    "n_long": (30, 80, "int"),
    "q_ratio": (0.55, 0.95, "float"),
    "n_persist": (2, 10, "int"),
    "n_trend": (30, 120, "int"),
}


def _atr(df, n_atr):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / n_atr, adjust=False, min_periods=n_atr).mean()


def indicators(df, n_atr, n_long, q_ratio, n_persist, n_trend):
    atr = _atr(df, n_atr)
    atr_avg = atr.rolling(n_long, min_periods=n_long).mean()
    ratio = atr / atr_avg
    is_contracted = ratio < q_ratio
    persist_count = is_contracted.rolling(n_persist, min_periods=n_persist).sum()
    sma_trend = df["close"].rolling(n_trend, min_periods=n_trend).mean()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_avg"] = atr_avg
    out["ratio"] = ratio
    out["persist_count"] = persist_count
    out["sma_trend"] = sma_trend
    return out


def generate_signals(df, n_atr, n_long, q_ratio, n_persist, n_trend):
    ind = indicators(df, n_atr, n_long, q_ratio, n_persist, n_trend)

    contraction_sostenida = ind["persist_count"] >= n_persist
    estructura_alcista = df["close"] > ind["sma_trend"]

    valid = ind["ratio"].notna() & ind["sma_trend"].notna() & ind["persist_count"].notna()

    entries = contraction_sostenida & estructura_alcista & valid
    entries = entries.fillna(False)

    expansion = ind["ratio"] > 1.0
    exits = expansion.fillna(False)

    return entries, exits