import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_canal": (20, 80, "int"),
    "n_filtro": (30, 150, "int"),
    "n_salida": (5, 40, "int"),
    "k_atr": (1.0, 5.0, "float"),
    "atr_n": (7, 30, "int"),
}


def indicators(df, n_canal, n_filtro, n_salida, k_atr, atr_n):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    canal_max = high.rolling(n_canal).max().shift(1)
    canal_min_salida = low.rolling(n_salida).min().shift(1)
    sma_filtro = close.rolling(n_filtro).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    out = pd.DataFrame(index=df.index)
    out["canal_max"] = canal_max
    out["canal_min_salida"] = canal_min_salida
    out["sma_filtro"] = sma_filtro
    out["atr"] = atr
    out["close"] = close
    return out


def generate_signals(df, n_canal, n_filtro, n_salida, k_atr, atr_n):
    ind = indicators(df, n_canal, n_filtro, n_salida, k_atr, atr_n)
    close = df["close"]

    breakout = close > ind["canal_max"]
    trend_ok = close > ind["sma_filtro"]
    entries = (breakout & trend_ok).fillna(False)

    exit_canal = (close < ind["canal_min_salida"]).fillna(False)

    n = len(df)
    stop_exit = pd.Series(False, index=df.index)
    in_position = False
    entry_close = np.nan
    entry_atr = np.nan

    close_vals = close.values
    atr_vals = ind["atr"].values
    entries_vals = entries.values
    exit_canal_vals = exit_canal.values
    stop_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            stop_level = entry_close - k_atr * entry_atr
            hit_stop = (not np.isnan(stop_level)) and (close_vals[i] < stop_level)
            hit_canal = exit_canal_vals[i]
            if hit_stop or hit_canal:
                stop_vals[i] = True
                in_position = False
        if (not in_position) and entries_vals[i]:
            in_position = True
            entry_close = close_vals[i]
            entry_atr = atr_vals[i]

    exits = pd.Series(stop_vals, index=df.index)

    return entries, exits