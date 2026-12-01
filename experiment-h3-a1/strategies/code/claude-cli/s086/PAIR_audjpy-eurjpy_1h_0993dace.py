import numpy as np
import pandas as pd

PARAM_SPACE = {
    "z_n": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "vol_n": (10, 100, "int"),
    "hold_max": (12, 240, "int"),
}


def indicators(df_a, df_b, z_n, z_entry, z_exit, vol_n, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = log_a - log_b
    spread_mean = spread.rolling(z_n, min_periods=z_n).mean()
    spread_std = spread.rolling(z_n, min_periods=z_n).std()
    zscore = (spread - spread_mean) / spread_std.replace(0.0, np.nan)

    ret_a = df_a["close"].pct_change()
    realized_vol_a = ret_a.rolling(vol_n, min_periods=vol_n).std()
    vol_median_a = realized_vol_a.rolling(vol_n, min_periods=vol_n).median()

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["spread_mean"] = spread_mean
    out["spread_std"] = spread_std
    out["zscore"] = zscore
    out["realized_vol_a"] = realized_vol_a
    out["vol_median_a"] = vol_median_a
    out["vol_confirm"] = realized_vol_a > vol_median_a
    return out


def generate_signals(df_a, df_b, z_n, z_entry, z_exit, vol_n, hold_max):
    ind = indicators(df_a, df_b, z_n, z_entry, z_exit, vol_n, hold_max)
    zscore = ind["zscore"]
    vol_confirm = ind["vol_confirm"].fillna(False)

    valid = zscore.notna()

    raw_long_entry = valid & vol_confirm & (zscore < -z_entry)
    raw_short_entry = valid & vol_confirm & (zscore > z_entry)

    n = len(df_a)
    entries_long = pd.Series(False, index=df_a.index)
    exits_long = pd.Series(False, index=df_a.index)
    entries_short = pd.Series(False, index=df_a.index)
    exits_short = pd.Series(False, index=df_a.index)

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_trade = 0

    z_vals = zscore.values
    long_signal = raw_long_entry.values
    short_signal = raw_short_entry.values
    valid_vals = valid.values

    for i in range(n):
        z = z_vals[i]

        if position == 0:
            if valid_vals[i] and long_signal[i]:
                entries_long.iloc[i] = True
                position = 1
                bars_in_trade = 0
            elif valid_vals[i] and short_signal[i]:
                entries_short.iloc[i] = True
                position = -1
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            exit_due_to_z = valid_vals[i] and abs(z) < z_exit
            exit_due_to_time = bars_in_trade >= hold_max

            if position == 1 and (exit_due_to_z or exit_due_to_time):
                exits_long.iloc[i] = True
                position = 0
                bars_in_trade = 0
            elif position == -1 and (exit_due_to_z or exit_due_to_time):
                exits_short.iloc[i] = True
                position = 0
                bars_in_trade = 0

    return entries_long, exits_long, entries_short, exits_short