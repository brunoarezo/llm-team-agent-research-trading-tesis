import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_n": (20, 120, "int"),
    "z_in": (1.2, 3.0, "float"),
    "z_out": (0.1, 1.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, z_n, z_in, z_out, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - log_b
    spread_mean = spread.rolling(window=z_n, min_periods=z_n).mean()
    spread_std = spread.rolling(window=z_n, min_periods=z_n).std()

    z = (spread - spread_mean) / spread_std.replace(0.0, np.nan)

    out = pd.DataFrame(index=spread.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["spread"] = spread
    out["spread_mean"] = spread_mean
    out["spread_std"] = spread_std
    out["z"] = z
    return out


def generate_signals(df_a, df_b, z_n, z_in, z_out, hold_max):
    ind = indicators(df_a, df_b, z_n, z_in, z_out, hold_max)
    z = ind["z"]

    n = len(z)
    entries_long = pd.Series(False, index=z.index)
    exits_long = pd.Series(False, index=z.index)
    entries_short = pd.Series(False, index=z.index)
    exits_short = pd.Series(False, index=z.index)

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    z_vals = z.to_numpy()

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            continue

        if position == 0:
            if zi < -z_in:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif zi > z_in:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            should_exit = (abs(zi) < z_out) or (bars_in_pos >= hold_max)
            if should_exit:
                if position == 1:
                    exits_long.iloc[i] = True
                else:
                    exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short