import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_entrada": (0, 4, "int"),
    "hora_entrada": (0, 23, "int"),
    "n_filtro": (10, 100, "int"),
    "hold_bars": (2, 48, "int"),
    "k_stop": (0.5, 4.0, "float"),
}


def indicators(df, dia_entrada, hora_entrada, n_filtro, hold_bars, k_stop):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma_close = close.rolling(window=n_filtro, min_periods=n_filtro).mean()
    ma_range = (high - low).rolling(window=n_filtro, min_periods=n_filtro).mean()

    ma_close_prev = ma_close.shift(1)
    close_prev = close.shift(1)

    participa = close_prev > ma_close_prev

    out = pd.DataFrame(index=df.index)
    out["ma_close"] = ma_close
    out["ma_range"] = ma_range
    out["close_prev"] = close_prev
    out["ma_close_prev"] = ma_close_prev
    out["participa"] = participa.astype(float)
    out["stop_level"] = close - k_stop * ma_range
    return out


def generate_signals(df, dia_entrada, hora_entrada, n_filtro, hold_bars, k_stop):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    idx = df.index

    ma_close = close.rolling(window=n_filtro, min_periods=n_filtro).mean()
    ma_range = (high - low).rolling(window=n_filtro, min_periods=n_filtro).mean()

    ma_close_prev = ma_close.shift(1)
    close_prev = close.shift(1)

    participa = close_prev > ma_close_prev

    es_dia = idx.dayofweek == dia_entrada
    es_hora = idx.hour == hora_entrada

    entries_raw = pd.Series(es_dia & es_hora, index=idx) & participa.fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.values
    ma_range_vals = ma_range.values
    entries_raw_vals = entries_raw.values

    in_position = False
    entry_idx = -1
    entry_price = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            stop_level = entry_price - k_stop * ma_range_vals[entry_idx]
            hit_time_exit = bars_held >= hold_bars
            hit_stop = (not np.isnan(stop_level)) and (close_vals[i] < stop_level)

            if hit_time_exit or hit_stop:
                exits[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
            continue

        if entries_raw_vals[i]:
            entries[i] = True
            in_position = True
            entry_idx = i
            entry_price = close_vals[i]

    entries = pd.Series(entries, index=idx)
    exits = pd.Series(exits, index=idx)

    return entries, exits