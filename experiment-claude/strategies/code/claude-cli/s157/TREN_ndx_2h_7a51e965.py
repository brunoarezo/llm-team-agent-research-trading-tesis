import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_fast": (5, 30, "int"),
    "n_slow": (20, 80, "int"),
    "n_exit": (5, 25, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, n_fast, n_slow, n_exit, hold_max):
    close = df["close"]
    low = df["low"]

    ma_fast = close.rolling(n_fast).mean()
    ma_slow = close.rolling(n_slow).mean()
    # valor de la media lenta hace n_slow barras (solo pasado, sin shift negativo)
    ma_slow_ref = ma_slow.shift(n_slow)

    # distancias continuas usadas para las condiciones de entrada/salida
    dist_low_fast = low - ma_fast          # <= 0 indica toque/perforación de MAf por el low
    dist_close_fast = close - ma_fast      # > 0 indica que el cierre recuperó MAf
    dist_close_slow = close - ma_slow      # < 0 indica pérdida de estructura
    slow_slope = ma_slow - ma_slow_ref     # > 0 indica media lenta ascendente

    # nivel de referencia para la salida por ruptura: mínimo de las n_exit barras
    # previas a la barra actual (no incluye la barra actual, es 100% causal)
    exit_stop_ref = low.shift(1).rolling(n_exit).min()

    out = pd.DataFrame(index=df.index)
    out["ma_fast"] = ma_fast
    out["ma_slow"] = ma_slow
    out["ma_slow_ref"] = ma_slow_ref
    out["dist_low_fast"] = dist_low_fast
    out["dist_close_fast"] = dist_close_fast
    out["dist_close_slow"] = dist_close_slow
    out["slow_slope"] = slow_slope
    out["exit_stop_ref"] = exit_stop_ref
    return out


def generate_signals(df, n_fast, n_slow, n_exit, hold_max):
    ind = indicators(df, n_fast, n_slow, n_exit, hold_max)
    close = df["close"]
    low = df["low"]

    uptrend = (ind["ma_fast"] > ind["ma_slow"]) & (ind["slow_slope"] > 0)
    touch_and_reclaim = (ind["dist_low_fast"] <= 0) & (ind["dist_close_fast"] > 0)

    entries_raw = (uptrend & touch_and_reclaim).fillna(False).to_numpy()
    exit_struct = (ind["dist_close_slow"] < 0).fillna(False).to_numpy()
    stop_ref = ind["exit_stop_ref"].to_numpy()
    close_arr = close.to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_stop = np.nan
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            cond_struct = exit_struct[i]
            cond_stop = (not np.isnan(entry_stop)) and (close_arr[i] < entry_stop)
            cond_hold = bars_held >= hold_max
            if cond_struct or cond_stop or cond_hold:
                exits[i] = True
                in_position = False
                entry_stop = np.nan
                bars_held = 0
                continue

        if not in_position:
            if entries_raw[i]:
                entries[i] = True
                in_position = True
                entry_stop = stop_ref[i]
                bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits