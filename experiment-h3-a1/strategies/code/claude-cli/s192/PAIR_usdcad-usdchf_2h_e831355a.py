import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_n": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.5, "float"),
    "hold_max": (10, 300, "int"),
}


def indicators(df_a, df_b, z_n, z_in, z_out, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)

    mean = spread.rolling(window=z_n, min_periods=z_n).mean()
    std = spread.rolling(window=z_n, min_periods=z_n).std()

    zscore = (spread - mean) / std.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["spread_mean"] = mean
    out["spread_std"] = std
    out["zscore"] = zscore

    return out


def generate_signals(df_a, df_b, z_n, z_in, z_out, hold_max):
    ind = indicators(df_a, df_b, z_n, z_in, z_out, hold_max)
    z = ind["zscore"]

    index = df_a.index
    n = len(index)

    entries_long = pd.Series(False, index=index)
    exits_long = pd.Series(False, index=index)
    entries_short = pd.Series(False, index=index)
    exits_short = pd.Series(False, index=index)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_trade = 0

    z_vals = z.to_numpy()

    for i in range(n):
        zi = z_vals[i]

        if position == 0:
            if not math.isnan(zi):
                if zi < -z_in:
                    entries_long.iloc[i] = True
                    position = 1
                    bars_in_trade = 0
                elif zi > z_in:
                    entries_short.iloc[i] = True
                    position = -1
                    bars_in_trade = 0
        else:
            bars_in_trade += 1
            should_exit = False

            if not math.isnan(zi):
                if position == 1 and zi >= -z_out:
                    should_exit = True
                elif position == -1 and zi <= z_out:
                    should_exit = True

            if bars_in_trade >= hold_max:
                should_exit = True

            if should_exit:
                if position == 1:
                    exits_long.iloc[i] = True
                else:
                    exits_short.iloc[i] = True
                position = 0
                bars_in_trade = 0

    return entries_long, exits_long, entries_short, exits_short