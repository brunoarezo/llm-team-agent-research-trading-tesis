import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ret_win": (5, 40, "int"),
    "vol_win": (10, 100, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.5, "float"),
    "hold_bars": (5, 80, "int"),
}


def _standardized_return(df, ret_win, vol_win):
    ret = df["close"].pct_change(ret_win)
    daily_ret = df["close"].pct_change()
    vol = daily_ret.rolling(vol_win).std()
    return ret / vol


def indicators(df_a, df_b, ret_win, vol_win, z_in, z_out, hold_bars):
    idx = df_a.index.intersection(df_b.index)
    a = df_a.loc[idx]
    b = df_b.loc[idx]

    std_ret_a = _standardized_return(a, ret_win, vol_win)
    std_ret_b = _standardized_return(b, ret_win, vol_win)

    spread = std_ret_a - std_ret_b

    spread_mean = spread.rolling(vol_win).mean()
    spread_std = spread.rolling(vol_win).std()

    zscore = (spread - spread_mean) / spread_std

    out = pd.DataFrame(index=idx)
    out["std_ret_a"] = std_ret_a
    out["std_ret_b"] = std_ret_b
    out["spread"] = spread
    out["spread_mean"] = spread_mean
    out["spread_std"] = spread_std
    out["zscore"] = zscore
    return out


def generate_signals(df_a, df_b, ret_win, vol_win, z_in, z_out, hold_bars):
    ind = indicators(df_a, df_b, ret_win, vol_win, z_in, z_out, hold_bars)
    idx = ind.index
    z = ind["zscore"]

    n = len(idx)
    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    z_vals = z.to_numpy()

    for i in range(n):
        zi = z_vals[i]

        if math.isnan(zi):
            bars_in_pos = bars_in_pos + 1 if position != 0 else 0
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
        elif position == 1:
            bars_in_pos += 1
            if abs(zi) < z_out or bars_in_pos >= hold_bars:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if abs(zi) < z_out or bars_in_pos >= hold_bars:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short