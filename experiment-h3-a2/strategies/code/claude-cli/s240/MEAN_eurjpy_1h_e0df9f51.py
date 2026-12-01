import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_lookback": (5, 30, "int"),
    "k_wick": (0.3, 2.0, "float"),
    "sma_len": (10, 100, "int"),
    "atr_len": (5, 30, "int"),
    "max_hold": (3, 40, "int"),
}


def indicators(df, n_lookback, k_wick, sma_len, atr_len, max_hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]

    # Minimo de N barras previas, excluyendo la barra actual
    low_n_prev = low.shift(1).rolling(window=n_lookback, min_periods=n_lookback).min()
    # Maximo de N barras previas, excluyendo la barra actual (referencia de salida)
    high_n_prev = high.shift(1).rolling(window=n_lookback, min_periods=n_lookback).max()

    # ATR(atr_len) con barras cerradas
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_len, min_periods=atr_len).mean()

    # SMA de cierre para filtro estructural
    sma = close.rolling(window=sma_len, min_periods=sma_len).mean()

    # Mecha inferior de la barra actual
    lower_wick = np.minimum(open_, close) - low

    # Penetracion y recuperacion dentro de la misma barra
    penetration = low_n_prev - low  # positivo si el low actual perfora low_n_prev
    recovery = close - low_n_prev   # positivo si el cierre recupera por encima de low_n_prev

    out = pd.DataFrame(index=df.index)
    out["low_n_prev"] = low_n_prev
    out["high_n_prev"] = high_n_prev
    out["atr"] = atr
    out["sma"] = sma
    out["lower_wick"] = lower_wick
    out["wick_over_atr"] = lower_wick / atr
    out["penetration"] = penetration
    out["recovery"] = recovery
    out["close"] = close
    return out


def generate_signals(df, n_lookback, k_wick, sma_len, atr_len, max_hold):
    ind = indicators(df, n_lookback, k_wick, sma_len, atr_len, max_hold)

    close = df["close"]
    low = df["low"]

    low_n_prev = ind["low_n_prev"]
    high_n_prev = ind["high_n_prev"]
    atr = ind["atr"]
    sma = ind["sma"]
    lower_wick = ind["lower_wick"]

    valid = low_n_prev.notna() & high_n_prev.notna() & atr.notna() & sma.notna()

    cond_sweep = low < low_n_prev
    cond_recover = close > low_n_prev
    cond_wick = lower_wick > (k_wick * atr)
    cond_structure = close > sma

    entries = valid & cond_sweep & cond_recover & cond_wick & cond_structure
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_arr = close.to_numpy()
    low_arr = low.to_numpy()
    high_n_prev_arr = high_n_prev.to_numpy()

    in_position = False
    pos_entry_i = -1
    pos_stop_low = np.nan
    pos_target = np.nan

    entry_set = set(entry_idx.tolist())
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held = i - pos_entry_i
            hit_target = close_arr[i] > pos_target
            hit_stop = close_arr[i] < pos_stop_low
            hit_time = bars_held >= max_hold
            if hit_target or hit_stop or hit_time:
                exits_arr[i] = True
                in_position = False

        if not in_position and i in entry_set:
            in_position = True
            pos_entry_i = i
            pos_stop_low = low_arr[i]
            pos_target = high_n_prev_arr[i]

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits