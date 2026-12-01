import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_window": (10, 40, "int"),
    "r_mult": (1.1, 3.0, "float"),
    "ma_period": (10, 60, "int"),
    "close_pos_thresh": (0.10, 0.40, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, vol_window, r_mult, ma_period, close_pos_thresh, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rng = high - low
    # Media del rango de las V barras PREVIAS a la barra actual (shift(1) antes
    # del rolling), para no incluir el propio rango de la barra en su umbral.
    avg_range = rng.shift(1).rolling(window=vol_window, min_periods=vol_window).mean()

    ma = close.rolling(window=ma_period, min_periods=ma_period).mean()

    mid = (high + low) / 2.0
    range_safe = rng.replace(0.0, np.nan)
    close_dev_norm = (close - mid).abs() / range_safe

    out = pd.DataFrame(
        {
            "range": rng,
            "avg_range": avg_range,
            "ma": ma,
            "close_dev_norm": close_dev_norm,
        },
        index=df.index,
    )
    return out


def generate_signals(df, vol_window, r_mult, ma_period, close_pos_thresh, hold_max):
    ind = indicators(df, vol_window, r_mult, ma_period, close_pos_thresh, hold_max)

    close = df["close"]
    low = df["low"]
    rng = ind["range"]
    avg_range = ind["avg_range"]
    ma = ind["ma"]
    close_dev_norm = ind["close_dev_norm"]

    # Señal detectada con la barra t ya cerrada (solo datos de t y anteriores).
    cond = (
        (rng > r_mult * avg_range)
        & (close_dev_norm < close_pos_thresh)
        & (close < ma)
    )
    cond = cond.fillna(False).astype(bool)

    # Entrada en la apertura de la barra siguiente a la señal.
    entries = cond.shift(1)
    entries = entries.fillna(False).astype(bool)

    # Mínimo de la barra señal (bar t), conocido antes de la apertura de t+1,
    # que es donde se ejecuta la entrada -> se usa como stop estructural.
    stop_level = low.shift(1)

    n = len(df)
    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    ma_arr = ma.to_numpy()
    low_arr = low.to_numpy()
    stop_arr = stop_level.to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0
    current_stop = np.nan

    for i in range(n):
        if in_position:
            bars_held += 1
            ma_val = ma_arr[i]
            exit_now = False

            if not np.isnan(ma_val) and close_arr[i] > ma_val:
                exit_now = True
            if bars_held >= hold_max:
                exit_now = True
            if not np.isnan(current_stop) and low_arr[i] < current_stop:
                exit_now = True

            if exit_now:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
                current_stop = np.nan
        elif entries_arr[i]:
            in_position = True
            bars_held = 0
            current_stop = stop_arr[i]

    exits = pd.Series(exits_arr, index=df.index)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits