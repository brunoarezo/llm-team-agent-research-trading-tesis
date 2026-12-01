import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (5, 30, "int"),
    "pct_bajo": (0.05, 0.5, "float"),
    "n_rango": (5, 40, "int"),
    "hold_bars": (3, 30, "int"),
    "k_atr": (0.5, 4.0, "float"),
}

# Ventana fija (no libre) para medir el percentil histórico del ATR.
_N_LOOKBACK = 100


def _rank_pct(window):
    # window incluye el valor actual en la última posición.
    current = window[-1]
    hist = window[:-1]
    if hist.size == 0:
        return np.nan
    return (hist < current).sum() / hist.size


def indicators(df, n_atr, pct_bajo, n_rango, hold_bars, k_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(n_atr).mean()

    # Percentil del ATR actual dentro de su historia reciente (solo pasado + presente).
    atr_rank = atr.rolling(_N_LOOKBACK).apply(_rank_pct, raw=True)

    # Máximo/mínimo de las n_rango barras ANTERIORES a la actual (excluida la actual).
    rolling_high_prev = high.shift(1).rolling(n_rango).max()
    rolling_low_prev = low.shift(1).rolling(n_rango).min()

    out = pd.DataFrame(
        {
            "atr": atr,
            "atr_rank": atr_rank,
            "rolling_high_prev": rolling_high_prev,
            "rolling_low_prev": rolling_low_prev,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_atr, pct_bajo, n_rango, hold_bars, k_atr):
    ind = indicators(df, n_atr, pct_bajo, n_rango, hold_bars, k_atr)
    close = df["close"]

    compressed = ind["atr_rank"] <= pct_bajo
    breakout_long = close > ind["rolling_high_prev"]
    raw_entry = (compressed & breakout_long).fillna(False)

    close_arr = close.values
    atr_arr = ind["atr"].values
    low_prev_arr = ind["rolling_low_prev"].values
    raw_entry_arr = raw_entry.values

    n = len(df)
    entries_out = np.zeros(n, dtype=bool)
    exits_out = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    entry_close = np.nan
    entry_atr = np.nan

    for i in range(n):
        if not in_position:
            if raw_entry_arr[i]:
                entries_out[i] = True
                in_position = True
                entry_idx = i
                entry_close = close_arr[i]
                entry_atr = atr_arr[i]
        else:
            bars_since = i - entry_idx
            stop_hit = (not np.isnan(entry_atr)) and (
                close_arr[i] < entry_close - k_atr * entry_atr
            )
            low_break = (not np.isnan(low_prev_arr[i])) and (
                close_arr[i] < low_prev_arr[i]
            )
            time_exit = bars_since >= hold_bars

            if stop_hit or low_break or time_exit:
                exits_out[i] = True
                in_position = False

    entries = pd.Series(entries_out, index=df.index)
    exits = pd.Series(exits_out, index=df.index)

    return entries, exits