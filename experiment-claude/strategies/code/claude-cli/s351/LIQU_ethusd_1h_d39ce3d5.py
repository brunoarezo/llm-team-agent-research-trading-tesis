import pandas as pd
import numpy as np

PARAM_SPACE = {
    "pct_n": (30, 200, "int"),
    "range_pct": (0.70, 0.98, "float"),
    "recover": (0.40, 0.80, "float"),
    "hold_max": (3, 40, "int"),
}


def indicators(df, pct_n, range_pct, recover, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    bar_range = (high - low) / close

    # Umbral de rango extremo: percentil móvil de las barras pasadas,
    # desplazado una barra para no usar la barra actual en su propio umbral.
    range_threshold = (
        bar_range.rolling(pct_n, min_periods=pct_n)
        .quantile(range_pct)
        .shift(1)
    )

    # Posición del cierre dentro del rango de la propia barra.
    rng = (high - low).replace(0, np.nan)
    close_position = (close - low) / rng

    recover_level = low + recover * (high - low)

    out = pd.DataFrame(index=df.index)
    out["bar_range"] = bar_range
    out["range_threshold"] = range_threshold
    out["close_position"] = close_position
    out["recover_level"] = recover_level
    return out


def generate_signals(df, pct_n, range_pct, recover, hold_max):
    ind = indicators(df, pct_n, range_pct, recover, hold_max)

    high = df["high"]
    low = df["low"]
    close = df["close"]

    extreme_range = ind["bar_range"] > ind["range_threshold"]
    recovered_close = close >= ind["recover_level"]

    entries = (extreme_range & recovered_close).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    high_arr = high.to_numpy()
    low_arr = low.to_numpy()
    close_arr = close.to_numpy()

    for i in entry_idx:
        entry_high = high_arr[i]
        entry_low = low_arr[i]
        exit_pos = None
        limit = min(n - 1, i + hold_max)
        for j in range(i + 1, limit + 1):
            # Stop: mínimo de la barra de entrada tocado o perforado.
            if low_arr[j] <= entry_low:
                exit_pos = j
                break
            # Objetivo: cierre supera el máximo de la barra de entrada.
            if close_arr[j] > entry_high:
                exit_pos = j
                break
        if exit_pos is None:
            exit_pos = limit
        exits.iloc[exit_pos] = True

    return entries, exits