import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "max_weekday_idx": (0, 4, "int"),      # 0=solo lunes ... 4=lunes a viernes
    "entry_hour": (0, 23, "int"),          # hora de inicio de la ventana de apertura europea
    "q_thresh": (0.05, 0.45, "float"),     # umbral de cuartil inferior sobre el rango alto-bajo
    "k_range": (1.0, 3.5, "float"),        # múltiplo máximo del rango respecto a la mediana
    "hold_bars": (2, 8, "int"),            # barras de permanencia fija
}


def indicators(df, max_weekday_idx, entry_hour, q_thresh, k_range, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    bar_range = (high - low)
    rng_safe = bar_range.replace(0, np.nan)
    pos_in_range = ((close - low) / rng_safe).fillna(0.5)

    # mediana del rango de las últimas 20 barras, usando solo información
    # estrictamente anterior a la barra actual (shift(1) antes del rolling).
    median_range = bar_range.shift(1).rolling(window=20, min_periods=20).median()

    weekday = pd.Series(df.index.weekday, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(
        {
            "bar_range": bar_range,
            "pos_in_range": pos_in_range,
            "median_range": median_range,
            "weekday": weekday,
            "hour": hour,
        },
        index=df.index,
    )
    return out


def generate_signals(df, max_weekday_idx, entry_hour, q_thresh, k_range, hold_bars):
    ind = indicators(df, max_weekday_idx, entry_hour, q_thresh, k_range, hold_bars)

    n = len(df)
    weekday = ind["weekday"].to_numpy()
    hour = ind["hour"].to_numpy()
    pos_in_range = ind["pos_in_range"].to_numpy()
    bar_range = ind["bar_range"].to_numpy()
    median_range = ind["median_range"].to_numpy()
    high = df["high"].to_numpy()
    close = df["close"].to_numpy()

    hour_2 = (entry_hour + 1) % 24

    eligible_day = weekday <= max_weekday_idx
    window_mask = (hour == entry_hour) | (hour == hour_2)
    low_quartile = pos_in_range <= q_thresh

    valid_median = ~np.isnan(median_range)
    range_ok = np.zeros(n, dtype=bool)
    range_ok[valid_median] = bar_range[valid_median] <= (k_range * median_range[valid_median])

    signal = eligible_day & window_mask & low_quartile & range_ok

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0
    signal_high = np.nan

    for t in range(n):
        if in_position:
            bars_held += 1
            exit_now = (close[t] > signal_high) or (bars_held >= hold_bars)
            if exit_now:
                exits[t] = True
                in_position = False
                bars_held = 0
                signal_high = np.nan

        if (not in_position) and t > 0 and signal[t - 1]:
            entries[t] = True
            in_position = True
            bars_held = 0
            signal_high = high[t - 1]

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s