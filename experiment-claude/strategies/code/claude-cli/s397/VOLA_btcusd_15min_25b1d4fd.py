import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_atr": (10, 150, "int"),
    "k_exp": (1.2, 5.0, "float"),
    "hold_bars": (2, 30, "int"),
}


def indicators(df, n_atr, k_exp, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rng = (high - low) / close

    # Media del rango relativo en las n_atr barras ANTERIORES a la actual
    # (excluye la barra actual para no usar información futura)
    atr_r = rng.shift(1).rolling(window=n_atr, min_periods=n_atr).mean()

    expansion_ratio = rng / atr_r

    # Posición del cierre dentro del rango de la barra (0 = en el low, 1 = en el high)
    bar_range = (high - low).replace(0, np.nan)
    close_pos = (close - low) / bar_range

    is_weekend = df.index.dayofweek.isin([5, 6])
    is_weekend = pd.Series(is_weekend, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["rng"] = rng
    out["atr_r"] = atr_r
    out["expansion_ratio"] = expansion_ratio
    out["close_pos"] = close_pos
    out["is_weekend"] = is_weekend.astype(float)
    out["k_exp"] = k_exp
    out["hold_bars"] = float(hold_bars)

    return out


def generate_signals(df, n_atr, k_exp, hold_bars):
    ind = indicators(df, n_atr, k_exp, hold_bars)

    expansion_ratio = ind["expansion_ratio"]
    close_pos = ind["close_pos"]
    is_weekend = ind["is_weekend"] > 0.5

    valid = expansion_ratio.notna() & close_pos.notna()

    entry_condition = (
        is_weekend
        & valid
        & (expansion_ratio > k_exp)
        & (close_pos <= 1.0 / 3.0)
    )

    entries = entry_condition.fillna(False)

    n = len(df)
    high_vals = df["high"].to_numpy()
    close_vals = df["close"].to_numpy()
    entries_arr = entries.to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    entry_indices = np.flatnonzero(entries_arr)

    for idx in entry_indices:
        entry_high = high_vals[idx]
        max_exit_idx = min(idx + hold_bars, n - 1)
        exit_idx = None
        # Buscar la primera barra posterior donde el cierre supere el máximo
        # de la barra de entrada, dentro de la ventana de hold_bars
        for j in range(idx + 1, max_exit_idx + 1):
            if close_vals[j] > entry_high:
                exit_idx = j
                break
        if exit_idx is None:
            exit_idx = max_exit_idx
        if exit_idx < n:
            exits_arr[exit_idx] = True

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits