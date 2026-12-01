import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ret_n": (5, 60, "int"),
    "z_window": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "hold_max": (5, 100, "int"),
}


def _compute(df_a, df_b, ret_n, z_window):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ret_a = np.log(close_a / close_a.shift(ret_n))
    log_ret_b = np.log(close_b / close_b.shift(ret_n))

    spread = log_ret_a - log_ret_b
    spread_mean = spread.rolling(z_window).mean()
    spread_std = spread.rolling(z_window).std()

    z = (spread - spread_mean) / spread_std

    dispersion = spread.rolling(z_window).std()
    dispersion_median = dispersion.expanding(min_periods=z_window).median()

    return spread, spread_mean, spread_std, z, dispersion, dispersion_median


def indicators(df_a, df_b, ret_n, z_window, z_entry, z_exit, hold_max):
    spread, spread_mean, spread_std, z, dispersion, dispersion_median = _compute(
        df_a, df_b, ret_n, z_window
    )

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["spread_mean"] = spread_mean
    out["spread_std"] = spread_std
    out["z"] = z
    out["dispersion"] = dispersion
    out["dispersion_median"] = dispersion_median

    return out


def generate_signals(df_a, df_b, ret_n, z_window, z_entry, z_exit, hold_max):
    spread, spread_mean, spread_std, z, dispersion, dispersion_median = _compute(
        df_a, df_b, ret_n, z_window
    )

    idx = df_a.index
    valid = z.notna() & dispersion.notna() & dispersion_median.notna()
    dispersion_ok = valid & (dispersion > dispersion_median)

    raw_long_entry = valid & dispersion_ok & (z < -z_entry)
    raw_short_entry = valid & dispersion_ok & (z > z_entry)
    raw_exit = valid & (z.abs() < z_exit)

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    position = 0  # 0 = flat, 1 = long spread, -1 = short spread
    bars_in_pos = 0

    raw_long_entry_vals = raw_long_entry.to_numpy()
    raw_short_entry_vals = raw_short_entry.to_numpy()
    raw_exit_vals = raw_exit.to_numpy()

    entries_long_vals = np.zeros(len(idx), dtype=bool)
    exits_long_vals = np.zeros(len(idx), dtype=bool)
    entries_short_vals = np.zeros(len(idx), dtype=bool)
    exits_short_vals = np.zeros(len(idx), dtype=bool)

    for i in range(len(idx)):
        if position == 0:
            if raw_long_entry_vals[i]:
                entries_long_vals[i] = True
                position = 1
                bars_in_pos = 0
            elif raw_short_entry_vals[i]:
                entries_short_vals[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if raw_exit_vals[i] or bars_in_pos >= hold_max:
                exits_long_vals[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if raw_exit_vals[i] or bars_in_pos >= hold_max:
                exits_short_vals[i] = True
                position = 0
                bars_in_pos = 0

    entries_long = pd.Series(entries_long_vals, index=idx)
    exits_long = pd.Series(exits_long_vals, index=idx)
    entries_short = pd.Series(entries_short_vals, index=idx)
    exits_short = pd.Series(exits_short_vals, index=idx)

    return entries_long, exits_long, entries_short, exits_short