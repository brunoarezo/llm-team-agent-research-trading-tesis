import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "win": (10, 60, "int"),
    "k_rng": (1.3, 3.5, "float"),
    "pos_lo": (0.20, 0.45, "float"),
    "pos_hi": (0.55, 0.85, "float"),
    "hold_max": (4, 48, "int"),
}


def indicators(df, win, k_rng, pos_lo, pos_hi, hold_max):
    eps = 1e-9

    rng = df["high"] - df["low"]
    # media del rango desplazada una barra para no usar la barra actual
    rng_ma = rng.rolling(window=win, min_periods=win).mean().shift(1)

    close_prev = df["close"].shift(1)

    close_pos = (df["close"] - df["low"]) / (rng + eps)

    is_extreme_bar = rng >= (k_rng * rng_ma)
    is_bearish_bar = df["close"] < close_prev
    is_reabsorbed = (close_pos >= pos_lo) & (close_pos <= pos_hi)

    out = pd.DataFrame(index=df.index)
    out["rng"] = rng
    out["rng_ma"] = rng_ma
    out["close_pos"] = close_pos
    out["close_prev"] = close_prev
    out["is_extreme_bar"] = is_extreme_bar
    out["is_bearish_bar"] = is_bearish_bar
    out["is_reabsorbed"] = is_reabsorbed

    return out


def generate_signals(df, win, k_rng, pos_lo, pos_hi, hold_max):
    ind = indicators(df, win, k_rng, pos_lo, pos_hi, hold_max)

    setup = (
        ind["is_extreme_bar"]
        & ind["is_bearish_bar"]
        & ind["is_reabsorbed"]
    )

    entries = setup.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    close = df["close"].values
    low = df["low"].values
    close_prev_target = ind["close_prev"].values  # close[t-1] en la barra de entrada
    extreme_low = low  # low[t] de la barra de entrada

    entry_idx = np.flatnonzero(entries.values)

    for i in entry_idx:
        target = close_prev_target[i]
        stop_low = extreme_low[i]
        if not np.isfinite(target) or not np.isfinite(stop_low):
            continue

        end = min(i + hold_max, n - 1)
        exit_pos = None
        for j in range(i + 1, end + 1):
            c = close[j]
            if c < stop_low:
                exit_pos = j
                break
            if c >= target:
                exit_pos = j
                break
        if exit_pos is None:
            exit_pos = end

        exits.iloc[exit_pos] = True

    return entries, exits