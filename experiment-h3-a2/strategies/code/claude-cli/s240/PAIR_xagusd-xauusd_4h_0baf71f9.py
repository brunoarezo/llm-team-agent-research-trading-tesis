import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback_bars": (2, 8, "int"),
    "vol_window": (10, 80, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.2, 1.5, "float"),
    "hold_max": (3, 30, "int"),
}


def indicators(df_a, df_b, lookback_bars, vol_window, entry_z, exit_z, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    ret_a_n = log_a - log_a.shift(lookback_bars)
    ret_b_n = log_b - log_b.shift(lookback_bars)
    ret_rel = ret_a_n - ret_b_n

    vol = ret_rel.rolling(window=vol_window, min_periods=vol_window).std()
    ret_rel_z = ret_rel / vol

    ret_a_1 = log_a - log_a.shift(1)
    ret_b_1 = log_b - log_b.shift(1)
    ret_rel_1 = ret_a_1 - ret_b_1

    out = pd.DataFrame(index=df_a.index)
    out["ret_rel"] = ret_rel
    out["vol"] = vol
    out["ret_rel_z"] = ret_rel_z
    out["ret_rel_last_bar"] = ret_rel_1
    return out


def generate_signals(df_a, df_b, lookback_bars, vol_window, entry_z, exit_z, hold_max):
    ind = indicators(df_a, df_b, lookback_bars, vol_window, entry_z, exit_z, hold_max)
    z = ind["ret_rel_z"]
    last_bar = ind["ret_rel_last_bar"]

    n = len(df_a)
    idx = df_a.index

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    valid = z.notna() & last_bar.notna()

    # Spread BARATO -> largo: z muy negativo y la última barra gira (retorno relativo positivo)
    raw_long_entry = valid & (z < -entry_z) & (last_bar > 0)
    # Spread CARO -> corto: z muy positivo y la última barra gira (retorno relativo negativo)
    raw_short_entry = valid & (z > entry_z) & (last_bar < 0)

    # Salidas por reversión hacia cero
    raw_long_exit_cross = valid & (z >= -exit_z)
    raw_short_exit_cross = valid & (z <= exit_z)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    z_vals = z.values
    long_entry_vals = raw_long_entry.values
    short_entry_vals = raw_short_entry.values
    long_exit_vals = raw_long_exit_cross.values
    short_exit_vals = raw_short_exit_cross.values
    valid_vals = valid.values

    el = np.zeros(n, dtype=bool)
    xl = np.zeros(n, dtype=bool)
    es = np.zeros(n, dtype=bool)
    xs = np.zeros(n, dtype=bool)

    for i in range(n):
        if not valid_vals[i]:
            if position != 0:
                bars_in_pos += 1
            continue

        if position == 1:
            bars_in_pos += 1
            if long_exit_vals[i] or bars_in_pos >= hold_max:
                xl[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if short_exit_vals[i] or bars_in_pos >= hold_max:
                xs[i] = True
                position = 0
                bars_in_pos = 0

        if position == 0:
            if long_entry_vals[i] and not short_entry_vals[i]:
                el[i] = True
                position = 1
                bars_in_pos = 0
            elif short_entry_vals[i] and not long_entry_vals[i]:
                es[i] = True
                position = -1
                bars_in_pos = 0

    entries_long = pd.Series(el, index=idx)
    exits_long = pd.Series(xl, index=idx)
    entries_short = pd.Series(es, index=idx)
    exits_short = pd.Series(xs, index=idx)

    return entries_long, exits_long, entries_short, exits_short