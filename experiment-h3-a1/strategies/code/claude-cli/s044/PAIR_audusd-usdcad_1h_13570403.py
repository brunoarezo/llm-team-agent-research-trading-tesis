import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_z": (20, 200, "int"),
    "k_entry": (1.0, 3.0, "float"),
    "k_exit": (0.1, 1.0, "float"),
    "k_stop": (2.5, 5.0, "float"),
    "hold_max": (12, 200, "int"),
}


def indicators(df_a, df_b, n_z, k_entry, k_exit, k_stop, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b_inv = -np.log(close_b)  # log(1/usdcad) = -log(usdcad)

    spread = log_a - log_b_inv

    mean = spread.rolling(window=n_z, min_periods=n_z).mean()
    std = spread.rolling(window=n_z, min_periods=n_z).std()

    z = (spread - mean) / std.replace(0.0, np.nan)

    ret_spread = spread.diff()
    realized_vol = ret_spread.rolling(window=n_z, min_periods=n_z).std()

    long_window = n_z * 5
    vol_percentile = realized_vol.rolling(window=long_window, min_periods=long_window).rank(pct=True)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["mean"] = mean
    out["std"] = std
    out["z"] = z
    out["realized_vol"] = realized_vol
    out["vol_percentile"] = vol_percentile

    return out


def generate_signals(df_a, df_b, n_z, k_entry, k_exit, k_stop, hold_max):
    ind = indicators(df_a, df_b, n_z, k_entry, k_exit, k_stop, hold_max)
    z = ind["z"]
    vol_percentile = ind["vol_percentile"]

    vol_max = 0.75
    low_vol_regime = vol_percentile < vol_max

    valid = z.notna() & vol_percentile.notna()

    raw_entry_long = (z < -k_entry) & low_vol_regime & valid
    raw_entry_short = (z > k_entry) & low_vol_regime & valid

    n = len(df_a)
    entries_long = pd.Series(False, index=df_a.index)
    exits_long = pd.Series(False, index=df_a.index)
    entries_short = pd.Series(False, index=df_a.index)
    exits_short = pd.Series(False, index=df_a.index)

    z_vals = z.values
    raw_long_vals = raw_entry_long.values
    raw_short_vals = raw_entry_short.values
    valid_vals = valid.values

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        v = valid_vals[i]

        if position == 0:
            if v and raw_long_vals[i]:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif v and raw_short_vals[i]:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            should_exit = False

            if v:
                if abs(zi) < k_exit:
                    should_exit = True
                elif abs(zi) > k_stop:
                    should_exit = True

            if bars_in_pos >= hold_max:
                should_exit = True

            if should_exit:
                if position == 1:
                    exits_long.iloc[i] = True
                else:
                    exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short