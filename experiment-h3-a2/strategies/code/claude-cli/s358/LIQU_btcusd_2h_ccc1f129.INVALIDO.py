import pandas as pd
import numpy as np

PARAM_SPACE = {
    "h_in": (0, 6, "int"),
    "window_len": (2, 6, "int"),
    "range_lookback": (6, 20, "int"),
    "k": (1.0, 2.0, "float"),
    "hold_bars": (2, 8, "int"),
    "tp": (0.005, 0.03, "float"),
}


def indicators(df, h_in, window_len, range_lookback, k, hold_bars, tp):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    # Rango relativo sobre las range_lookback barras previas ya cerradas
    roll_high = high.rolling(range_lookback).max()
    roll_low = low.rolling(range_lookback).min()
    range_rel = (roll_high - roll_low) / close
    range_rel_prev = range_rel.shift(1)
    range_median = range_rel.rolling(60).median()
    range_median_prev = range_median.shift(1)

    expansion_ratio = range_rel_prev / range_median_prev

    # Volumen de la barra previa (ya cerrada) vs su mediana de 60 barras
    vol_prev = volume.shift(1)
    vol_median = volume.rolling(60).median()
    vol_median_prev = vol_median.shift(1)
    vol_ratio = vol_prev / vol_median_prev

    hour = df.index.hour
    window_end = (h_in + window_len) % 24
    if h_in < window_end:
        in_window = (hour >= h_in) & (hour < window_end)
    else:
        in_window = (hour >= h_in) | (hour < window_end)
    in_window = pd.Series(in_window, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["range_rel_prev"] = range_rel_prev
    out["range_median_prev"] = range_median_prev
    out["expansion_ratio"] = expansion_ratio
    out["vol_prev"] = vol_prev
    out["vol_median_prev"] = vol_median_prev
    out["vol_ratio"] = vol_ratio
    out["in_window"] = in_window.astype(float)
    return out


def generate_signals(df, h_in, window_len, range_lookback, k, hold_bars, tp):
    ind = indicators(df, h_in, window_len, range_lookback, k, hold_bars, tp)

    close = df["close"]

    expansion_cond = ind["expansion_ratio"] > k
    low_vol_cond = ind["vol_ratio"] < 1.0
    window_cond = ind["in_window"] > 0.5

    valid = ind["expansion_ratio"].notna() & ind["vol_ratio"].notna()

    # Solo se dispara la entrada en la PRIMERA barra de la ventana
    first_bar_in_window = window_cond & (~window_cond.shift(1).fillna(False))

    entries = first_bar_in_window & expansion_cond & low_vol_cond & valid
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_arr = close.to_numpy()

    for i in entry_idx:
        entry_price = close_arr[i]
        exit_i = min(i + hold_bars, n - 1)
        for j in range(i + 1, min(i + hold_bars + 1, n)):
            ret = (close_arr[j] - entry_price) / entry_price
            if ret > tp:
                exit_i = j
                break
        exits.iloc[exit_i] = True

    return entries, exits