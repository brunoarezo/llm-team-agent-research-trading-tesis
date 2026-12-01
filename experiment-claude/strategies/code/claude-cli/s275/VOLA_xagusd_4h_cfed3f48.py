import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (7, 28, "int"),
    "range_mult": (1.2, 2.8, "float"),
    "body_frac": (0.15, 0.55, "float"),
    "hold_max": (2, 15, "int"),
}


def indicators(df, atr_n, range_mult, body_frac, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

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

    bar_range = high - low
    range_rel = bar_range / atr
    body = (close - open_).abs()
    body_ratio = body / bar_range.replace(0, np.nan)

    expansion_no_disp = (range_rel >= range_mult) & (body_ratio <= body_frac)
    isolated_episode = range_rel.shift(1) < range_mult

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["bar_range"] = bar_range
    out["range_rel"] = range_rel
    out["body_ratio"] = body_ratio
    out["expansion_no_disp"] = expansion_no_disp.astype(float)
    out["isolated_episode"] = isolated_episode.astype(float)
    out["normalized"] = (bar_range < atr).astype(float)
    return out


def generate_signals(df, atr_n, range_mult, body_frac, hold_max):
    ind = indicators(df, atr_n, range_mult, body_frac, hold_max)
    n = len(df)

    cond_t1 = ind["expansion_no_disp"].fillna(0).astype(bool)
    cond_t2 = ind["isolated_episode"].fillna(0).astype(bool)

    # Condicion evaluada sobre la barra t-1 (ya cerrada) para decidir entrada
    # en apertura de t: desplazamos una posicion la señal combinada.
    signal_prev_bar = (cond_t1 & cond_t2).shift(1).fillna(False)

    normalized = ind["normalized"].fillna(0).astype(bool)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0

    entry_arr = signal_prev_bar.to_numpy()
    norm_arr = normalized.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            if norm_arr[i] or bars_in_pos >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_pos = 0
        else:
            if entry_arr[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_pos = 0

    entries[:] = entries_arr
    exits[:] = exits_arr

    return entries, exits