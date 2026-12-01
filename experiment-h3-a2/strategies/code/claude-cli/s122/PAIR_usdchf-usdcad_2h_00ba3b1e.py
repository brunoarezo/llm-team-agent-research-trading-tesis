import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (10, 80, "int"),
    "z_window": (20, 150, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.2, "float"),
    "hold_max": (10, 120, "int"),
}


def indicators(df_a, df_b, lookback, z_window, z_entry, z_exit, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    ret_a = np.log(close_a / close_a.shift(lookback))
    ret_b = np.log(close_b / close_b.shift(lookback))

    spread = ret_a - ret_b

    mean = spread.rolling(z_window).mean()
    std = spread.rolling(z_window).std()

    z = (spread - mean) / std.replace(0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["spread"] = spread
    out["mean"] = mean
    out["std"] = std
    out["zscore"] = z

    return out


def generate_signals(df_a, df_b, lookback, z_window, z_entry, z_exit, hold_max):
    ind = indicators(df_a, df_b, lookback, z_window, z_entry, z_exit, hold_max)
    z = ind["zscore"]

    n = len(z)
    entries_long = pd.Series(False, index=z.index)
    exits_long = pd.Series(False, index=z.index)
    entries_short = pd.Series(False, index=z.index)
    exits_short = pd.Series(False, index=z.index)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_trade = 0

    z_values = z.values

    for i in range(n):
        zi = z_values[i]

        if np.isnan(zi):
            if position != 0:
                bars_in_trade += 1
            continue

        if position == 0:
            if zi < -z_entry:
                entries_long.iloc[i] = True
                position = 1
                bars_in_trade = 0
            elif zi > z_entry:
                entries_short.iloc[i] = True
                position = -1
                bars_in_trade = 0
        elif position == 1:
            bars_in_trade += 1
            if abs(zi) < z_exit or bars_in_trade >= hold_max:
                exits_long.iloc[i] = True
                position = 0
                bars_in_trade = 0
        elif position == -1:
            bars_in_trade += 1
            if abs(zi) < z_exit or bars_in_trade >= hold_max:
                exits_short.iloc[i] = True
                position = 0
                bars_in_trade = 0

    return entries_long, exits_long, entries_short, exits_short