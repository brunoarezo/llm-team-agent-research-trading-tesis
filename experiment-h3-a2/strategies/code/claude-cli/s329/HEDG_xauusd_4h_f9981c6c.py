import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_len": (10, 40, "int"),
    "caida_atr": (0.6, 2.2, "float"),
    "rango_mult": (1.1, 2.5, "float"),
    "lookback": (5, 30, "int"),
    "hold_max": (4, 40, "int"),
}


def _atr(df, atr_len):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(atr_len, min_periods=atr_len).mean()


def indicators(df, atr_len, caida_atr, rango_mult, lookback, hold_max):
    open_ = df["open"]
    close = df["close"]
    high = df["high"]
    low = df["low"]

    tr = pd.concat(
        [
            high - low,
            (high - close.shift(1)).abs(),
            (low - close.shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr_prev = tr.rolling(atr_len, min_periods=atr_len).mean().shift(1)
    rango = high - low
    rango_media_prev = rango.rolling(atr_len, min_periods=atr_len).mean().shift(1)

    caida = open_ - close
    caida_norm = caida / atr_prev
    rango_ratio = rango / rango_media_prev

    min_lookback_prev = low.rolling(lookback, min_periods=lookback).min().shift(1)
    sma_cierres = close.rolling(lookback, min_periods=lookback).mean()

    out = pd.DataFrame(index=df.index)
    out["atr_prev"] = atr_prev
    out["caida"] = caida
    out["caida_norm"] = caida_norm
    out["rango_ratio"] = rango_ratio
    out["min_lookback_prev"] = min_lookback_prev
    out["sma_cierres"] = sma_cierres
    return out


def generate_signals(df, atr_len, caida_atr, rango_mult, lookback, hold_max):
    ind = indicators(df, atr_len, caida_atr, rango_mult, lookback, hold_max)

    close = df["close"]
    open_ = df["open"]

    cond_caida = (close < open_) & (ind["caida_norm"] > caida_atr)
    cond_rango = ind["rango_ratio"] > rango_mult
    cond_zona = close < ind["min_lookback_prev"]

    signal = cond_caida & cond_rango & cond_zona
    signal = signal.fillna(False)

    entries = signal.shift(1).fillna(False).astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_pos = False
    bars_in_pos = 0
    entry_idx = -1

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    sma_arr = ind["sma_cierres"].to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_pos and entries_arr[i]:
            in_pos = True
            bars_in_pos = 0
            entry_idx = i
            continue

        if in_pos:
            bars_in_pos += 1
            absorbed = (not np.isnan(sma_arr[i])) and (close_arr[i] > sma_arr[i])
            expired = bars_in_pos >= hold_max
            if absorbed or expired:
                exits_arr[i] = True
                in_pos = False
                bars_in_pos = 0
                entry_idx = -1

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits