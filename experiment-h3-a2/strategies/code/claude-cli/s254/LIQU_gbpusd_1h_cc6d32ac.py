import pandas as pd
import numpy as np

PARAM_SPACE = {
    "N": (5, 30, "int"),
    "wick_ratio": (0.3, 0.9, "float"),
    "vol_mult": (1.0, 3.0, "float"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, N, wick_ratio, vol_mult, hold_max):
    # Mínimo de las N barras PREVIAS a la actual (no incluye la barra t)
    low_min_prev = df["low"].shift(1).rolling(N).min()

    # Volumen medio de las 20 barras PREVIAS a la actual
    vol_mean_prev = df["volume"].shift(1).rolling(20).mean()

    rng = df["high"] - df["low"]
    close_pos = (df["close"] - df["low"]) / rng.replace(0, np.nan)

    vol_ratio = df["volume"] / vol_mean_prev

    swept = (df["low"] < low_min_prev).astype(float)
    recovered = (df["close"] > low_min_prev).astype(float)

    out = pd.DataFrame(
        {
            "low_min_prev": low_min_prev,
            "vol_mean_prev": vol_mean_prev,
            "close_pos": close_pos,
            "vol_ratio": vol_ratio,
            "swept": swept,
            "recovered": recovered,
        },
        index=df.index,
    )
    return out


def generate_signals(df, N, wick_ratio, vol_mult, hold_max):
    ind = indicators(df, N, wick_ratio, vol_mult, hold_max)

    raw_signal = (
        (df["low"] < ind["low_min_prev"])
        & (df["close"] > ind["low_min_prev"])
        & (ind["close_pos"] > wick_ratio)
        & (df["volume"] > vol_mult * ind["vol_mean_prev"])
    ).fillna(False).to_numpy()

    high_arr = df["high"].to_numpy()
    low_arr = df["low"].to_numpy()
    close_arr = df["close"].to_numpy()

    n = len(df)
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_bar_idx = -1
    ref_high = np.nan
    ref_low = np.nan

    for t in range(n):
        if in_position:
            bars_held = t - entry_bar_idx
            reversal_ok = close_arr[t] > ref_high
            breakdown = close_arr[t] < ref_low
            timeout = bars_held >= hold_max
            if reversal_ok or breakdown or timeout:
                exits_arr[t] = True
                in_position = False

        if (not in_position) and raw_signal[t]:
            entries_arr[t] = True
            in_position = True
            entry_bar_idx = t
            ref_high = high_arr[t]
            ref_low = low_arr[t]

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits