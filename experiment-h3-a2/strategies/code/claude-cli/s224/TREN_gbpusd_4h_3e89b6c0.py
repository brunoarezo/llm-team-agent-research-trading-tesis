import pandas as pd
import numpy as np

PARAM_SPACE = {
    "fast_ma": (10, 40, "int"),
    "slow_ma": (40, 120, "int"),
    "band_k": (0.2, 1.5, "float"),
    "persist_n": (3, 10, "int"),
    "persist_m": (5, 15, "int"),
}


def indicators(df, fast_ma, slow_ma, band_k, persist_n, persist_m):
    close = df["close"]

    fast_mean = close.rolling(fast_ma).mean()
    fast_std = close.rolling(fast_ma).std()
    upper_band = fast_mean + band_k * fast_std

    half = max(1, slow_ma // 2)
    slow_mean = close.rolling(slow_ma).mean()
    slow_mean_prev = slow_mean.shift(half)
    slope = slow_mean - slow_mean_prev

    above_band = (close > upper_band).astype(float)
    # n efectivo: nunca puede superar la ventana m, para que la condicion
    # de persistencia sea siempre alcanzable en vez de contradictoria.
    n_eff = min(persist_n, persist_m)
    persist_count = above_band.rolling(persist_m).sum()

    out = pd.DataFrame(index=df.index)
    out["fast_mean"] = fast_mean
    out["fast_std"] = fast_std
    out["upper_band"] = upper_band
    out["slow_mean"] = slow_mean
    out["slow_mean_prev"] = slow_mean_prev
    out["slope"] = slope
    out["above_band"] = above_band
    out["persist_count"] = persist_count
    out["persist_n_eff"] = float(n_eff)
    return out


def generate_signals(df, fast_ma, slow_ma, band_k, persist_n, persist_m):
    ind = indicators(df, fast_ma, slow_ma, band_k, persist_n, persist_m)
    close = df["close"]

    n_eff = min(persist_n, persist_m)

    persist_ok = ind["persist_count"] >= n_eff
    slope_positive = ind["slope"] > 0
    slope_negative = ind["slope"] < 0
    below_fast = close < ind["fast_mean"]

    entries = (persist_ok & slope_positive).fillna(False)
    exits = (below_fast | slope_negative).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits