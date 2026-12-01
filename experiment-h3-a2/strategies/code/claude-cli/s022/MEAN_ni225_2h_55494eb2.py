import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_rango": (60, 140, "int"),
    "pct_bajo": (0.10, 0.25, "float"),
    "pct_salida": (0.45, 0.65, "float"),
    "hold_bars": (15, 40, "int"),
    "min_bars_desde_min": (2, 8, "int"),
}


def indicators(df, n_rango, pct_bajo, pct_salida, hold_bars, min_bars_desde_min):
    low = df["low"]
    high = df["high"]
    close = df["close"]

    roll_min = low.rolling(window=n_rango, min_periods=n_rango).min()
    roll_max = high.rolling(window=n_rango, min_periods=n_rango).max()
    rango = roll_max - roll_min

    range_pos = (close - roll_min) / rango.replace(0, np.nan)

    def _bars_since_min(arr):
        # posicion 0 = barra mas antigua de la ventana, ultima posicion = barra actual
        return float(len(arr) - 1 - np.argmin(arr))

    bars_since_min = low.rolling(window=n_rango, min_periods=n_rango).apply(
        _bars_since_min, raw=True
    )

    return pd.DataFrame(
        {
            "roll_min": roll_min,
            "roll_max": roll_max,
            "range_pos": range_pos,
            "bars_since_min": bars_since_min,
        },
        index=df.index,
    )


def generate_signals(df, n_rango, pct_bajo, pct_salida, hold_bars, min_bars_desde_min):
    ind = indicators(df, n_rango, pct_bajo, pct_salida, hold_bars, min_bars_desde_min)
    range_pos = ind["range_pos"]
    bars_since_min = ind["bars_since_min"]

    entries = ((range_pos < pct_bajo) & (bars_since_min >= min_bars_desde_min)).fillna(False)

    exit_range = (range_pos > pct_salida).fillna(False)

    n = len(df)
    idx_arr = np.arange(n)
    entry_positions = np.where(entries.values, idx_arr, -1)
    last_entry_idx = pd.Series(entry_positions, index=df.index).replace(-1, np.nan).ffill()

    bars_since_entry = idx_arr - last_entry_idx.values
    has_prior_entry = last_entry_idx.notna().values
    exit_time = pd.Series(
        (bars_since_entry >= hold_bars) & has_prior_entry, index=df.index
    ).fillna(False)

    exits = (exit_range | exit_time).fillna(False)

    return entries, exits