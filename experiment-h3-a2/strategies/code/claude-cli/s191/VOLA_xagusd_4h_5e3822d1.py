import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (5, 30, "int"),
    "mult_range": (1.0, 3.0, "float"),
    "mult_vol": (1.0, 3.0, "float"),
    "hold_max": (2, 20, "int"),
    "n_vol_med": (20, 80, "int"),
}


def indicators(df, n_atr, mult_range, mult_vol, hold_max, n_vol_med):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # ATR calculado hasta dos barras atrás (shift(2)) para que, al evaluar
    # la barra anterior (shift(1) en generate_signals), el ATR no incluya
    # información de esa misma barra.
    atr = tr.rolling(window=n_atr, min_periods=n_atr).mean().shift(1)

    bar_range = high - low
    range_ratio = bar_range / atr

    vol_median = volume.rolling(window=n_vol_med, min_periods=n_vol_med).median()
    vol_ratio = volume / vol_median

    close_pos = (close - low) / bar_range.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr"] = atr
    out["bar_range"] = bar_range
    out["range_ratio"] = range_ratio
    out["vol_median"] = vol_median
    out["vol_ratio"] = vol_ratio
    out["close_pos"] = close_pos
    return out


def generate_signals(df, n_atr, mult_range, mult_vol, hold_max, n_vol_med):
    ind = indicators(df, n_atr, mult_range, mult_vol, hold_max, n_vol_med)

    # Todas las condiciones se evalúan sobre la barra anterior (shift(1)),
    # de modo que la entrada se produce en la apertura de la barra actual
    # usando solo información ya cerrada.
    range_ratio_prev = ind["range_ratio"].shift(1)
    vol_ratio_prev = ind["vol_ratio"].shift(1)
    close_pos_prev = ind["close_pos"].shift(1)
    signal_low_prev = df["low"].shift(1)

    cond_range = range_ratio_prev > mult_range
    cond_vol = vol_ratio_prev > mult_vol
    cond_close_pos = close_pos_prev > 0.66

    entries = cond_range & cond_vol & cond_close_pos
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0
    stop_level = np.nan

    entries_arr = entries.to_numpy()
    close_arr = df["close"].to_numpy()
    signal_low_arr = signal_low_prev.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held += 1
            hit_time = bars_held >= hold_max
            hit_stop = (not np.isnan(stop_level)) and (close_arr[i] < stop_level)
            if hit_time or hit_stop:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
                stop_level = np.nan
                # Una barra no puede simultáneamente cerrar y abrir posición
                # en esta implementación secuencial.
                continue

        if (not in_position) and entries_arr[i]:
            in_position = True
            bars_held = 0
            stop_level = signal_low_arr[i]

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits