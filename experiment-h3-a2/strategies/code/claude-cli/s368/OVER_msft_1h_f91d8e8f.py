import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_cierre": (0.05, 0.45, "float"),
    "k_barras": (2, 10, "int"),
    "hold_max": (1, 5, "int"),
}


def indicators(df, umbral_cierre, k_barras, hold_max):
    rng = df["high"] - df["low"]
    rng_safe = rng.replace(0.0, np.nan)

    close_pos = (df["close"] - df["low"]) / rng_safe
    bar_return = df["close"] / df["open"] - 1.0
    k_return = df["close"] / df["close"].shift(k_barras) - 1.0

    out = pd.DataFrame(index=df.index)
    out["close_pos"] = close_pos
    out["bar_return"] = bar_return
    out["k_return"] = k_return
    return out


def generate_signals(df, umbral_cierre, k_barras, hold_max):
    ind = indicators(df, umbral_cierre, k_barras, hold_max)

    close_pos = ind["close_pos"]
    bar_return = ind["bar_return"]
    k_return = ind["k_return"]

    entries = (
        (bar_return < 0.0)
        & (close_pos < umbral_cierre)
        & (k_return < 0.0)
    ).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_positions = np.flatnonzero(entries.to_numpy())
    for pos in entry_positions:
        exit_pos = min(pos + hold_max, n - 1)
        exits.iloc[exit_pos] = True

    return entries, exits