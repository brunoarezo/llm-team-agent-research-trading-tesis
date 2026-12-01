import numpy as np
import pandas as pd

PARAM_SPACE = {
    "lookback": (30, 150, "int"),
    "z_win": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.0, "float"),
    "hold_bars": (20, 300, "int"),
}


def indicators(df_a, df_b, lookback, z_win, z_in, z_out, hold_bars):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    norm_a = log_a - log_a.shift(lookback)
    norm_b = log_b - log_b.shift(lookback)

    spread = norm_a - norm_b

    mean = spread.rolling(z_win).mean()
    std = spread.rolling(z_win).std(ddof=0)

    z = (spread - mean) / std.replace(0.0, np.nan)

    spread_vol = spread.rolling(z_win).std(ddof=0)
    vol_median = spread_vol.rolling(500, min_periods=z_win).median()

    out = pd.DataFrame(index=df_a.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["norm_a"] = norm_a
    out["norm_b"] = norm_b
    out["spread"] = spread
    out["mean"] = mean
    out["std"] = std
    out["zscore"] = z
    out["spread_vol"] = spread_vol
    out["vol_median"] = vol_median

    return out


def generate_signals(df_a, df_b, lookback, z_win, z_in, z_out, hold_bars):
    ind = indicators(df_a, df_b, lookback, z_win, z_in, z_out, hold_bars)
    z = ind["zscore"]
    spread_vol = ind["spread_vol"]
    vol_median = ind["vol_median"]

    n = len(df_a)
    idx = df_a.index

    vol_cap = 2.0
    vol_ok = spread_vol <= (vol_cap * vol_median)
    vol_ok = vol_ok.fillna(False)

    z_valid = z.notna()

    raw_long_entry = (z < -z_in) & vol_ok & z_valid
    raw_short_entry = (z > z_in) & vol_ok & z_valid
    exit_signal = (z.abs() < z_out) & z_valid

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    raw_long_arr = raw_long_entry.to_numpy()
    raw_short_arr = raw_short_entry.to_numpy()
    exit_arr = exit_signal.to_numpy()
    valid_arr = z_valid.to_numpy()

    el = np.zeros(n, dtype=bool)
    xl = np.zeros(n, dtype=bool)
    es = np.zeros(n, dtype=bool)
    xs = np.zeros(n, dtype=bool)

    for i in range(n):
        if not valid_arr[i]:
            continue

        if position == 1:
            bars_in_pos += 1
            if exit_arr[i] or bars_in_pos >= hold_bars:
                xl[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if exit_arr[i] or bars_in_pos >= hold_bars:
                xs[i] = True
                position = 0
                bars_in_pos = 0
        else:
            if raw_long_arr[i] and not raw_short_arr[i]:
                el[i] = True
                position = 1
                bars_in_pos = 0
            elif raw_short_arr[i] and not raw_long_arr[i]:
                es[i] = True
                position = -1
                bars_in_pos = 0

    entries_long = pd.Series(el, index=idx)
    exits_long = pd.Series(xl, index=idx)
    entries_short = pd.Series(es, index=idx)
    exits_short = pd.Series(xs, index=idx)

    return entries_long, exits_long, entries_short, exits_short