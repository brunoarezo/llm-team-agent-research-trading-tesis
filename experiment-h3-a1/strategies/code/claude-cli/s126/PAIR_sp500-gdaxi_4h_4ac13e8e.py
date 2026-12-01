import numpy as np
import pandas as pd

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "lookback_z": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "hold_max": (5, 60, "int"),
}


def _compute_spread_z(df_a, df_b, lookback, lookback_z):
    close_a = df_a["close"]
    close_b = df_b["close"]

    ret_a = np.log(close_a / close_a.shift(lookback))
    ret_b = np.log(close_b / close_b.shift(lookback))
    spread = ret_a - ret_b

    mean = spread.rolling(lookback_z).mean()
    std = spread.rolling(lookback_z).std()
    z = (spread - mean) / std.replace(0, np.nan)

    return spread, mean, std, z


def indicators(df_a, df_b, lookback, lookback_z, entry_z, hold_max):
    spread, mean, std, z = _compute_spread_z(df_a, df_b, lookback, lookback_z)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["spread_mean"] = mean
    out["spread_std"] = std
    out["z"] = z
    return out


def generate_signals(df_a, df_b, lookback, lookback_z, entry_z, hold_max):
    _, _, _, z = _compute_spread_z(df_a, df_b, lookback, lookback_z)

    n = len(z)
    entries_long = pd.Series(False, index=z.index)
    exits_long = pd.Series(False, index=z.index)
    entries_short = pd.Series(False, index=z.index)
    exits_short = pd.Series(False, index=z.index)

    z_vals = z.to_numpy()

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_trade = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            continue

        if position == 0:
            if zi < -entry_z:
                entries_long.iloc[i] = True
                position = 1
                bars_in_trade = 0
            elif zi > entry_z:
                entries_short.iloc[i] = True
                position = -1
                bars_in_trade = 0
        elif position == 1:
            bars_in_trade += 1
            if zi >= 0 or bars_in_trade >= hold_max:
                exits_long.iloc[i] = True
                position = 0
                bars_in_trade = 0
        elif position == -1:
            bars_in_trade += 1
            if zi <= 0 or bars_in_trade >= hold_max:
                exits_short.iloc[i] = True
                position = 0
                bars_in_trade = 0

    return entries_long, exits_long, entries_short, exits_short