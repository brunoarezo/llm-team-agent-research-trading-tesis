import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_win": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (-0.5, 1.0, "float"),
    "max_bars": (10, 150, "int"),
}


def _build_spread(df_a, df_b, z_win):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    # spread = log(audusd) + log(usdcad): la exposicion al USD se duplica
    # y el residuo es el diferencial AUD-CAD.
    spread = log_a + log_b

    mean = spread.rolling(window=z_win, min_periods=z_win).mean()
    std = spread.rolling(window=z_win, min_periods=z_win).std()

    z = (spread - mean) / std.replace(0.0, np.nan)

    return spread, mean, std, z


def indicators(df_a, df_b, z_win, z_entry, z_exit, max_bars):
    spread, mean, std, z = _build_spread(df_a, df_b, z_win)

    out = pd.DataFrame(index=spread.index)
    out["log_a"] = np.log(df_a.loc[spread.index, "close"])
    out["log_b"] = np.log(df_b.loc[spread.index, "close"])
    out["spread"] = spread
    out["spread_mean"] = mean
    out["spread_std"] = std
    out["zscore"] = z

    return out


def generate_signals(df_a, df_b, z_win, z_entry, z_exit, max_bars):
    spread, mean, std, z = _build_spread(df_a, df_b, z_win)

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
            bars_in_trade = bars_in_trade + 1 if position != 0 else 0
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
            if zi > -z_exit or bars_in_trade >= max_bars:
                exits_long.iloc[i] = True
                position = 0
                bars_in_trade = 0
        elif position == -1:
            bars_in_trade += 1
            if zi < z_exit or bars_in_trade >= max_bars:
                exits_short.iloc[i] = True
                position = 0
                bars_in_trade = 0

    return entries_long, exits_long, entries_short, exits_short