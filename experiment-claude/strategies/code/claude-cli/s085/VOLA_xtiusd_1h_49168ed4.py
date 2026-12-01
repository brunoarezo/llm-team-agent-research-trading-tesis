import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "n_lookback": (20, 120, "int"),
    "pct_bajo": (0.05, 0.40, "float"),
    "mult_exp": (1.2, 4.0, "float"),
    "hold_max": (3, 60, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    hl = df["high"] - df["low"]
    hc = (df["high"] - prev_close).abs()
    lc = (df["low"] - prev_close).abs()
    return pd.concat([hl, hc, lc], axis=1).max(axis=1)


def indicators(df, atr_n, n_lookback, pct_bajo, mult_exp, hold_max):
    true_range = _true_range(df)
    atr = true_range.rolling(atr_n).mean()
    range_norm = atr / df["close"]
    range_norm_threshold = range_norm.rolling(n_lookback).quantile(pct_bajo)
    volume_mean = df["volume"].rolling(n_lookback).mean()

    out = pd.DataFrame(index=df.index)
    out["true_range"] = true_range
    out["atr"] = atr
    out["range_norm"] = range_norm
    out["range_norm_threshold"] = range_norm_threshold
    out["volume_mean"] = volume_mean
    return out


def generate_signals(df, atr_n, n_lookback, pct_bajo, mult_exp, hold_max):
    ind = indicators(df, atr_n, n_lookback, pct_bajo, mult_exp, hold_max)

    compresion = ind["range_norm"] <= ind["range_norm_threshold"]
    tics_bajos = df["volume"] < ind["volume_mean"]

    entries = (compresion & tics_bajos).fillna(False)

    entry_num = entries.astype(int).cumsum()
    bars_since_entry = entries.groupby(entry_num).cumcount()

    atr_at_entry = ind["atr"].where(entries).ffill()

    expansion = ind["true_range"] > (mult_exp * atr_at_entry)
    hold_agotado = bars_since_entry >= hold_max

    exits = (expansion.fillna(False) | hold_agotado) & (entry_num > 0)

    return entries, exits