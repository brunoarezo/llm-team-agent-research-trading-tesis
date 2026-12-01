import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (10, 60, "int"),
    "vol_n": (5, 40, "int"),
    "entry_z": (1.0, 3.5, "float"),
    "exit_z": (0.1, 1.5, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, lookback, vol_n, entry_z, exit_z, hold_max):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a["close"].reindex(idx)
    close_b = df_b["close"].reindex(idx)

    ret_a = close_a.pct_change()
    ret_b = close_b.pct_change()

    cumret_a = close_a / close_a.shift(lookback) - 1.0
    cumret_b = close_b / close_b.shift(lookback) - 1.0

    vol_a = ret_a.rolling(vol_n, min_periods=vol_n).std()
    vol_b = ret_b.rolling(vol_n, min_periods=vol_n).std()
    vol_a = vol_a.replace(0.0, np.nan)
    vol_b = vol_b.replace(0.0, np.nan)

    scale = math.sqrt(float(lookback))
    r_a = cumret_a / (vol_a * scale)
    r_b = cumret_b / (vol_b * scale)

    d = r_a - r_b
    d_mean = d.rolling(lookback, min_periods=lookback).mean()
    d_std = d.rolling(lookback, min_periods=lookback).std()
    d_std = d_std.replace(0.0, np.nan)

    z = (d - d_mean) / d_std

    out = pd.DataFrame(index=idx)
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["cumret_a"] = cumret_a
    out["cumret_b"] = cumret_b
    out["vol_a"] = vol_a
    out["vol_b"] = vol_b
    out["r_a"] = r_a
    out["r_b"] = r_b
    out["d"] = d
    out["d_mean"] = d_mean
    out["d_std"] = d_std
    out["z"] = z
    return out


def generate_signals(df_a, df_b, lookback, vol_n, entry_z, exit_z, hold_max):
    ind = indicators(df_a, df_b, lookback, vol_n, entry_z, exit_z, hold_max)
    z = ind["z"]
    n = len(z)
    idx = z.index

    z_vals = z.to_numpy()

    raw_entry_long = z_vals < -entry_z
    raw_entry_short = z_vals > entry_z
    raw_exit = np.abs(z_vals) < exit_z

    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    state = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    bars_held = 0

    for i in range(n):
        valid = not np.isnan(z_vals[i])

        if state == 0:
            if valid and raw_entry_long[i]:
                entries_long[i] = True
                state = 1
                bars_held = 0
            elif valid and raw_entry_short[i]:
                entries_short[i] = True
                state = -1
                bars_held = 0
        else:
            bars_held += 1
            close_by_signal = valid and raw_exit[i]
            close_by_time = bars_held >= hold_max
            if close_by_signal or close_by_time:
                if state == 1:
                    exits_long[i] = True
                else:
                    exits_short[i] = True
                state = 0
                bars_held = 0

    entradas_largo = pd.Series(entries_long, index=idx)
    salidas_largo = pd.Series(exits_long, index=idx)
    entradas_corto = pd.Series(entries_short, index=idx)
    salidas_corto = pd.Series(exits_short, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto