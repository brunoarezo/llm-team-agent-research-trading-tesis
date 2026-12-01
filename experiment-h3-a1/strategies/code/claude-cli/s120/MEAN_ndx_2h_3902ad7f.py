import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_down": (2, 10, "int"),
    "ma_largo": (50, 400, "int"),
    "hold_max": (5, 60, "int"),
}


def _consecutive_count(mask):
    """Cuenta de barras consecutivas en las que `mask` es True, terminando
    en la barra actual. Es 0 donde `mask` es False. Solo usa datos pasados
    y presentes (mask ya viene construida sin adelantar información)."""
    mask = mask.fillna(False)
    groups = (mask != mask.shift(1)).cumsum()
    run_length = mask.groupby(groups).cumcount() + 1
    return run_length.where(mask, 0).astype(int)


def indicators(df, n_down, ma_largo, hold_max):
    close = df["close"]
    high = df["high"]

    down_mask = close < close.shift(1)
    up_mask = close > close.shift(1)

    consecutive_down = _consecutive_count(down_mask)
    consecutive_up = _consecutive_count(up_mask)

    sma_largo = close.rolling(window=ma_largo, min_periods=ma_largo).mean()

    # Máximo de las n_down barras PREVIAS a la barra actual (no incluye la
    # barra actual): referencia de resistencia formada durante la secuencia
    # bajista, usada luego como nivel de salida.
    threshold_level = high.shift(1).rolling(window=n_down, min_periods=n_down).max()

    out = pd.DataFrame(index=df.index)
    out["consecutive_down"] = consecutive_down
    out["consecutive_up"] = consecutive_up
    out["sma_largo"] = sma_largo
    out["threshold_level"] = threshold_level
    return out


def generate_signals(df, n_down, ma_largo, hold_max):
    close = df["close"]
    ind = indicators(df, n_down, ma_largo, hold_max)

    consecutive_down = ind["consecutive_down"]
    consecutive_up = ind["consecutive_up"]
    sma_largo = ind["sma_largo"]
    threshold_level = ind["threshold_level"]

    # Condición de entrada evaluada solo con datos de la barra actual y
    # anteriores: secuencia de n_down cierres a la baja + régimen alcista.
    entry_raw = (consecutive_down >= n_down) & (close > sma_largo) & sma_largo.notna()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    entry_raw_vals = entry_raw.to_numpy()
    close_vals = close.to_numpy()
    consecutive_up_vals = consecutive_up.to_numpy()
    threshold_vals = threshold_level.to_numpy()

    in_position = False
    bars_in_trade = 0
    entry_threshold = np.nan

    for i in range(n):
        if not in_position:
            if entry_raw_vals[i] and not np.isnan(threshold_vals[i]):
                entries[i] = True
                in_position = True
                bars_in_trade = 0
                entry_threshold = threshold_vals[i]
        else:
            bars_in_trade += 1
            reclaim_exit = (not np.isnan(entry_threshold)) and (close_vals[i] > entry_threshold)
            reversal_exit = consecutive_up_vals[i] >= 2
            time_exit = bars_in_trade >= hold_max

            if reclaim_exit or reversal_exit or time_exit:
                exits[i] = True
                in_position = False
                entry_threshold = np.nan

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits