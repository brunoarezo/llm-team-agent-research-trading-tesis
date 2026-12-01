import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_n": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "hold_max": (10, 200, "int"),
    "vol_n": (20, 200, "int"),
}


def indicators(df_a, df_b, z_n, z_entry, z_exit, hold_max, vol_n):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - log_b

    spread_mean = spread.rolling(window=z_n, min_periods=z_n).mean()
    spread_std = spread.rolling(window=z_n, min_periods=z_n).std()

    zscore = (spread - spread_mean) / spread_std

    vol_median = spread_std.rolling(window=vol_n, min_periods=vol_n).median()
    vol_ok = spread_std > vol_median

    out = pd.DataFrame(index=spread.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["spread"] = spread
    out["spread_mean"] = spread_mean
    out["spread_std"] = spread_std
    out["zscore"] = zscore
    out["vol_median"] = vol_median
    out["vol_ok"] = vol_ok

    return out


def generate_signals(df_a, df_b, z_n, z_entry, z_exit, hold_max, vol_n):
    ind = indicators(df_a, df_b, z_n, z_entry, z_exit, hold_max, vol_n)
    zscore = ind["zscore"]
    vol_ok = ind["vol_ok"]

    n = len(zscore)
    index = zscore.index

    entries_long = pd.Series(False, index=index)
    exits_long = pd.Series(False, index=index)
    entries_short = pd.Series(False, index=index)
    exits_short = pd.Series(False, index=index)

    valid = zscore.notna() & vol_ok.notna()

    z = zscore.to_numpy()
    v = vol_ok.to_numpy(dtype=bool)
    ok = valid.to_numpy()

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_trade = 0

    e_long = np.zeros(n, dtype=bool)
    x_long = np.zeros(n, dtype=bool)
    e_short = np.zeros(n, dtype=bool)
    x_short = np.zeros(n, dtype=bool)

    for i in range(n):
        if not ok[i]:
            if position != 0:
                bars_in_trade += 1
            continue

        zi = z[i]

        if position == 0:
            if v[i] and zi < -z_entry:
                position = 1
                bars_in_trade = 0
                e_long[i] = True
            elif v[i] and zi > z_entry:
                position = -1
                bars_in_trade = 0
                e_short[i] = True
        elif position == 1:
            bars_in_trade += 1
            if zi > -z_exit or bars_in_trade >= hold_max:
                position = 0
                x_long[i] = True
        elif position == -1:
            bars_in_trade += 1
            if zi < z_exit or bars_in_trade >= hold_max:
                position = 0
                x_short[i] = True

    entries_long = pd.Series(e_long, index=index)
    exits_long = pd.Series(x_long, index=index)
    entries_short = pd.Series(e_short, index=index)
    exits_short = pd.Series(x_short, index=index)

    return entries_long, exits_long, entries_short, exits_short