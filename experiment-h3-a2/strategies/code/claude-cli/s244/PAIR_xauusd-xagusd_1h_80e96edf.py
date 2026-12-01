import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_window": (20, 200, "int"),
    "z_entry": (1.0, 3.5, "float"),
    "z_exit": (0.1, 1.5, "float"),
    "hold_max": (10, 200, "int"),
    "vol_cap": (1.2, 4.0, "float"),
}


def indicators(df_a, df_b, z_window, z_entry, z_exit, hold_max, vol_cap):
    close_a = df_a["close"]
    close_b = df_b["close"]

    s = np.log(close_a) - np.log(close_b)

    mean = s.rolling(window=z_window, min_periods=z_window).mean()
    std = s.rolling(window=z_window, min_periods=z_window).std(ddof=0)

    z = (s - mean) / std.replace(0.0, np.nan)

    # Filtro de régimen: la volatilidad reciente del spread no debe superar
    # la mediana histórica (ventana de 500 barras, pasado únicamente)
    # multiplicada por vol_cap.
    std_median = std.rolling(window=500, min_periods=z_window).median()
    vol_ok = std <= (std_median * vol_cap)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = s
    out["mean"] = mean
    out["std"] = std
    out["zscore"] = z
    out["std_median_500"] = std_median
    out["vol_ok"] = vol_ok

    return out


def generate_signals(df_a, df_b, z_window, z_entry, z_exit, hold_max, vol_cap):
    ind = indicators(df_a, df_b, z_window, z_entry, z_exit, hold_max, vol_cap)
    z = ind["zscore"]
    vol_ok = ind["vol_ok"].fillna(False)

    n = len(df_a)
    idx = df_a.index

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    valid = z.notna()

    raw_long_entry = valid & vol_ok & (z < -z_entry)
    raw_short_entry = valid & vol_ok & (z > z_entry)
    raw_exit_signal = valid & (z.abs() < z_exit)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    z_vals = z.to_numpy()
    long_entry_vals = raw_long_entry.to_numpy()
    short_entry_vals = raw_short_entry.to_numpy()
    exit_signal_vals = raw_exit_signal.to_numpy()

    el = np.zeros(n, dtype=bool)
    xl = np.zeros(n, dtype=bool)
    es = np.zeros(n, dtype=bool)
    xs = np.zeros(n, dtype=bool)

    for i in range(n):
        if position == 0:
            if long_entry_vals[i]:
                position = 1
                bars_in_pos = 0
                el[i] = True
            elif short_entry_vals[i]:
                position = -1
                bars_in_pos = 0
                es[i] = True
        elif position == 1:
            bars_in_pos += 1
            if exit_signal_vals[i] or bars_in_pos >= hold_max:
                xl[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if exit_signal_vals[i] or bars_in_pos >= hold_max:
                xs[i] = True
                position = 0
                bars_in_pos = 0

    entries_long = pd.Series(el, index=idx)
    exits_long = pd.Series(xl, index=idx)
    entries_short = pd.Series(es, index=idx)
    exits_short = pd.Series(xs, index=idx)

    return entries_long, exits_long, entries_short, exits_short