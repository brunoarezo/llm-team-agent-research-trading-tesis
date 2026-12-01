import numpy as np
import pandas as pd

PARAM_SPACE = {
    "z_n": (60, 250, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "shock_n": (3, 20, "int"),
    "shock_mult": (1.0, 4.0, "float"),
    "hold_max": (10, 60, "int"),
}


def indicators(df_a, df_b, z_n, z_entry, shock_n, shock_mult, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - log_b
    spread_mean = spread.rolling(window=z_n, min_periods=z_n).mean()
    spread_std = spread.rolling(window=z_n, min_periods=z_n).std()
    z = (spread - spread_mean) / spread_std

    mid_log = 0.5 * (log_a + log_b)
    mid_ret = mid_log.diff(shock_n)
    mid_ret_std = mid_ret.rolling(window=z_n, min_periods=z_n).std()
    shock_active = mid_ret.abs() >= (shock_mult * mid_ret_std)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["spread_mean"] = spread_mean
    out["spread_std"] = spread_std
    out["z"] = z
    out["mid_ret"] = mid_ret
    out["mid_ret_std"] = mid_ret_std
    out["shock_active"] = shock_active

    return out


def generate_signals(df_a, df_b, z_n, z_entry, shock_n, shock_mult, hold_max):
    ind = indicators(df_a, df_b, z_n, z_entry, shock_n, shock_mult, hold_max)

    z = ind["z"]
    shock_active = ind["shock_active"].fillna(False)

    valid = z.notna() & ind["mid_ret_std"].notna()

    cheap = valid & (z < -z_entry) & (~shock_active)
    expensive = valid & (z > z_entry) & (~shock_active)

    n = len(df_a)
    entries_long = pd.Series(False, index=df_a.index)
    exits_long = pd.Series(False, index=df_a.index)
    entries_short = pd.Series(False, index=df_a.index)
    exits_short = pd.Series(False, index=df_a.index)

    z_arr = z.to_numpy()
    cheap_arr = cheap.to_numpy()
    expensive_arr = expensive.to_numpy()
    shock_arr = shock_active.to_numpy()
    valid_arr = valid.to_numpy()

    el = np.zeros(n, dtype=bool)
    xl = np.zeros(n, dtype=bool)
    es = np.zeros(n, dtype=bool)
    xs = np.zeros(n, dtype=bool)

    exit_z = 0.3
    position = 0  # 0 = flat, 1 = long spread, -1 = short spread
    bars_in_pos = 0

    for i in range(n):
        if not valid_arr[i]:
            if position != 0:
                bars_in_pos += 1
            continue

        zi = z_arr[i]

        if position == 1:
            bars_in_pos += 1
            if (abs(zi) < exit_z) or shock_arr[i] or (bars_in_pos >= hold_max):
                xl[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if (abs(zi) < exit_z) or shock_arr[i] or (bars_in_pos >= hold_max):
                xs[i] = True
                position = 0
                bars_in_pos = 0

        if position == 0:
            if cheap_arr[i]:
                el[i] = True
                position = 1
                bars_in_pos = 0
            elif expensive_arr[i]:
                es[i] = True
                position = -1
                bars_in_pos = 0

    entries_long = pd.Series(el, index=df_a.index)
    exits_long = pd.Series(xl, index=df_a.index)
    entries_short = pd.Series(es, index=df_a.index)
    exits_short = pd.Series(xs, index=df_a.index)

    return entries_long, exits_long, entries_short, exits_short