import numpy as np
import pandas as pd

PARAM_SPACE = {
    "z_n": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.0, "float"),
    "hold_bars": (5, 60, "int"),
}


def indicators(df_a, df_b, z_n, z_in, z_out, hold_bars):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)
    mean = spread.rolling(window=z_n).mean()
    std = spread.rolling(window=z_n).std()
    zscore = (spread - mean) / std
    spread_ret = spread.diff()

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["mean"] = mean
    out["std"] = std
    out["zscore"] = zscore
    out["spread_ret"] = spread_ret
    return out


def generate_signals(df_a, df_b, z_n, z_in, z_out, hold_bars):
    ind = indicators(df_a, df_b, z_n, z_in, z_out, hold_bars)
    zscore = ind["zscore"]
    spread_ret_prev = ind["spread_ret"].shift(1)

    n = len(df_a)
    idx = df_a.index

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    position = 0  # 0 = flat, 1 = long spread, -1 = short spread
    bars_in_trade = 0

    z_vals = zscore.values
    ret_vals = spread_ret_prev.values

    for i in range(n):
        z = z_vals[i]
        r = ret_vals[i]

        if np.isnan(z) or np.isnan(r):
            continue

        if position == 0:
            if z < -z_in and r < 0:
                entries_long.iloc[i] = True
                position = 1
                bars_in_trade = 0
            elif z > z_in and r > 0:
                entries_short.iloc[i] = True
                position = -1
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            if position == 1:
                if abs(z) < z_out or bars_in_trade >= hold_bars:
                    exits_long.iloc[i] = True
                    position = 0
                    bars_in_trade = 0
            elif position == -1:
                if abs(z) < z_out or bars_in_trade >= hold_bars:
                    exits_short.iloc[i] = True
                    position = 0
                    bars_in_trade = 0

    return entries_long, exits_long, entries_short, exits_short