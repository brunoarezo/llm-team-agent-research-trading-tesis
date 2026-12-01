import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_n": (10, 80, "int"),
    "hold_bars": (3, 30, "int"),
    "atr_n": (5, 30, "int"),
    "tp_atr": (1.0, 6.0, "float"),
}


def indicators(df, sma_n, hold_bars, atr_n, tp_atr):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]

    sma = close.rolling(sma_n, min_periods=sma_n).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    pullback = (close < open_) | (close < prev_close)
    trend_up = close > sma

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["atr"] = atr
    out["trend_up"] = trend_up.astype(float)
    out["pullback"] = pullback.astype(float)
    out["close_over_sma"] = close - sma
    return out


def generate_signals(df, sma_n, hold_bars, atr_n, tp_atr):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    n = len(df)

    sma = close.rolling(sma_n, min_periods=sma_n).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    trend_up = close > sma
    pullback = (close < open_) | (close < prev_close)

    raw_entry = (trend_up & pullback).fillna(False).to_numpy()
    close_vals = close.to_numpy()
    sma_vals = sma.to_numpy()
    atr_vals = atr.to_numpy()
    valid = (~np.isnan(sma_vals)) & (~np.isnan(atr_vals))

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    entry_price = np.nan

    for i in range(n):
        if not in_position:
            if valid[i] and raw_entry[i]:
                entries[i] = True
                in_position = True
                entry_idx = i
                entry_price = close_vals[i]
        else:
            bars_held = i - entry_idx
            hit_time = bars_held >= hold_bars
            hit_regime_break = (not np.isnan(sma_vals[i])) and (close_vals[i] < sma_vals[i])
            ret = close_vals[i] - entry_price
            atr_ref = atr_vals[entry_idx] if not np.isnan(atr_vals[entry_idx]) else atr_vals[i]
            hit_tp = (not np.isnan(atr_ref)) and (ret > tp_atr * atr_ref)

            if hit_time or hit_regime_break or hit_tp:
                exits[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits