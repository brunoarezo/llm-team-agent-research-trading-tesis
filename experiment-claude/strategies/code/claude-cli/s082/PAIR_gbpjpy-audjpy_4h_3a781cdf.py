import numpy as np
import pandas as pd

PARAM_SPACE = {
    "lookback_z": (40, 300, "int"),
    "entry_z": (1.0, 3.5, "float"),
    "exit_z": (0.1, 1.5, "float"),
    "hold_max": (5, 80, "int"),
}


def indicators(df_a, df_b, lookback_z, entry_z, exit_z, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b

    mean = spread.rolling(window=lookback_z, min_periods=lookback_z).mean()
    std = spread.rolling(window=lookback_z, min_periods=lookback_z).std()

    zscore = (spread - mean) / std.replace(0.0, np.nan)

    bullish_bar = df_a["close"] > df_a["open"]
    bearish_bar = df_a["close"] < df_a["open"]

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["mean"] = mean
    out["std"] = std
    out["zscore"] = zscore
    out["bullish_bar"] = bullish_bar
    out["bearish_bar"] = bearish_bar
    return out


def generate_signals(df_a, df_b, lookback_z, entry_z, exit_z, hold_max):
    ind = indicators(df_a, df_b, lookback_z, entry_z, exit_z, hold_max)
    zscore = ind["zscore"]
    bullish_bar = ind["bullish_bar"]
    bearish_bar = ind["bearish_bar"]

    n = len(df_a)
    idx = df_a.index

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    position = 0  # 0 = flat, 1 = long spread, -1 = short spread
    bars_in_trade = 0

    z_vals = zscore.to_numpy()
    bull_vals = bullish_bar.to_numpy()
    bear_vals = bearish_bar.to_numpy()

    for i in range(n):
        z = z_vals[i]

        if np.isnan(z):
            continue

        if position == 0:
            if z < -entry_z and bull_vals[i]:
                entries_long.iloc[i] = True
                position = 1
                bars_in_trade = 0
            elif z > entry_z and bear_vals[i]:
                entries_short.iloc[i] = True
                position = -1
                bars_in_trade = 0
        elif position == 1:
            bars_in_trade += 1
            if z >= -exit_z or bars_in_trade >= hold_max:
                exits_long.iloc[i] = True
                position = 0
                bars_in_trade = 0
        elif position == -1:
            bars_in_trade += 1
            if z <= exit_z or bars_in_trade >= hold_max:
                exits_short.iloc[i] = True
                position = 0
                bars_in_trade = 0

    return entries_long, exits_long, entries_short, exits_short