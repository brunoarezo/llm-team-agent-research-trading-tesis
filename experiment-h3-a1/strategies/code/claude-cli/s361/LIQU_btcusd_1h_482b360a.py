import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_entrada": (18, 23, "int"),
    "n_rango": (3, 20, "int"),
    "f_calma": (0.4, 1.2, "float"),
    "hold_bars": (3, 12, "int"),
    "k_stop": (1.0, 4.0, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def indicators(df, hora_entrada, n_rango, f_calma, hold_bars, k_stop):
    tr = _true_range(df)

    range_short = tr.rolling(window=n_rango, min_periods=n_rango).mean()
    range_long = tr.rolling(window=100, min_periods=100).mean()

    # Se usan valores previos a la barra actual (barras cerradas anteriores)
    range_short_prev = range_short.shift(1)
    range_long_prev = range_long.shift(1)

    calm_ratio = range_short_prev / range_long_prev
    is_calm = calm_ratio < f_calma

    hour_of_day = df.index.hour
    in_window = pd.Series(hour_of_day == hora_entrada, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["range_short_prev"] = range_short_prev
    out["range_long_prev"] = range_long_prev
    out["calm_ratio"] = calm_ratio
    out["is_calm"] = is_calm.astype(float)
    out["in_window"] = in_window.astype(float)

    return out


def generate_signals(df, hora_entrada, n_rango, f_calma, hold_bars, k_stop):
    ind = indicators(df, hora_entrada, n_rango, f_calma, hold_bars, k_stop)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_window = ind["in_window"].astype(bool).values
    is_calm = ind["is_calm"].astype(bool).values
    range_short_prev = ind["range_short_prev"].values
    close = df["close"].values
    low = df["low"].values

    valid = in_window & is_calm & ~np.isnan(range_short_prev)

    position_open = False
    entry_idx = -1
    entry_price = np.nan
    stop_level = np.nan

    for i in range(n):
        if not position_open:
            if valid[i]:
                position_open = True
                entry_idx = i
                entry_price = close[i]
                stop_level = entry_price - k_stop * range_short_prev[i]
                entries.iloc[i] = True
        else:
            bars_held = i - entry_idx
            hit_stop = low[i] < stop_level
            time_exit = bars_held >= hold_bars

            if hit_stop or time_exit:
                exits.iloc[i] = True
                position_open = False
                entry_idx = -1
                entry_price = np.nan
                stop_level = np.nan

    return entries, exits