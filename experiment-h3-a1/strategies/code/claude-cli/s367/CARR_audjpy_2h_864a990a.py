import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_estructura": (30, 150, "int"),
    "n_retro": (5, 30, "int"),
    "n_atr": (5, 30, "int"),
    "k_retro": (0.3, 1.5, "float"),
    "hold_max": (10, 80, "int"),
}


def indicators(df, n_estructura, n_retro, n_atr, k_retro, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    close_prev = close.shift(1)
    high_prev = high.shift(1)
    low_prev = low.shift(1)

    min_estructural = low_prev.rolling(n_estructura).min()
    sma_estructura = close_prev.rolling(n_estructura).mean()

    tr = pd.concat(
        [
            high_prev - low_prev,
            (high_prev - close_prev.shift(1)).abs(),
            (low_prev - close_prev.shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(n_atr).mean()

    max_high_retro = high_prev.rolling(n_retro).max()

    retroceso = (max_high_retro - close_prev) / atr

    out = pd.DataFrame(index=df.index)
    out["min_estructural"] = min_estructural
    out["sma_estructura"] = sma_estructura
    out["atr"] = atr
    out["max_high_retro"] = max_high_retro
    out["retroceso"] = retroceso
    out["regimen_alcista"] = (close_prev > sma_estructura) & (low_prev > min_estructural)
    out["retroceso_superficial"] = (retroceso >= k_retro) & (retroceso <= 3 * k_retro)
    out["reanudacion"] = close_prev > close_prev.shift(1)

    return out


def generate_signals(df, n_estructura, n_retro, n_atr, k_retro, hold_max):
    close = df["close"]

    ind = indicators(df, n_estructura, n_retro, n_atr, k_retro, hold_max)

    entries = (
        ind["regimen_alcista"]
        & ind["retroceso_superficial"]
        & ind["reanudacion"]
    ).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    min_est_arr = ind["min_estructural"].to_numpy()
    max_high_arr = ind["max_high_retro"].to_numpy()
    close_arr = close.to_numpy()

    for i in entry_idx:
        min_estructural_entrada = min_est_arr[i]
        max_high_entrada = max_high_arr[i]

        if np.isnan(min_estructural_entrada) or np.isnan(max_high_entrada):
            continue

        exit_pos = None
        limit = min(n - 1, i + hold_max)
        for j in range(i + 1, limit + 1):
            c = close_arr[j]
            if c > max_high_entrada:
                exit_pos = j
                break
            if c < min_estructural_entrada:
                exit_pos = j
                break
            if j == limit:
                exit_pos = j
                break

        if exit_pos is not None:
            exits.iloc[exit_pos] = True

    return entries, exits