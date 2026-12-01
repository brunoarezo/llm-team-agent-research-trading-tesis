import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_tend": (20, 100, "int"),
    "act_n": (2, 12, "int"),
    "q_bajo": (0.05, 0.45, "float"),
    "vol_win": (150, 450, "int"),
    "hold_bars": (5, 40, "int"),
}


def indicators(df, ma_tend, act_n, q_bajo, vol_win, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    sma_tend = close.rolling(window=ma_tend, min_periods=ma_tend).mean()

    vol_ma = volume.rolling(window=act_n, min_periods=act_n).mean()
    vol_thresh = vol_ma.rolling(window=vol_win, min_periods=vol_win).quantile(q_bajo)

    rng = (high - low).replace(0, np.nan)
    close_pos = (close - low) / rng
    close_pos = close_pos.fillna(0.5)

    out = pd.DataFrame(index=df.index)
    out["sma_tend"] = sma_tend
    out["vol_ma"] = vol_ma
    out["vol_thresh"] = vol_thresh
    out["close_pos"] = close_pos
    return out


def generate_signals(df, ma_tend, act_n, q_bajo, vol_win, hold_bars):
    ind = indicators(df, ma_tend, act_n, q_bajo, vol_win, hold_bars)

    close = df["close"]
    sma = ind["sma_tend"]
    vol_ma = ind["vol_ma"]
    vol_thresh = ind["vol_thresh"]
    close_pos = ind["close_pos"]

    structure_up = close > sma
    contraction = vol_ma < vol_thresh
    upper_third = close_pos > (2.0 / 3.0)

    raw_entry = structure_up & contraction & upper_third

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    structure_arr = structure_up.to_numpy()
    raw_entry_arr = raw_entry.to_numpy()

    in_position = False
    bars_in_pos = 0

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            lost_structure = not structure_arr[i]
            if bars_in_pos >= hold_bars or lost_structure:
                exits.iloc[i] = True
                in_position = False
                bars_in_pos = 0
            continue

        if raw_entry_arr[i]:
            entries.iloc[i] = True
            in_position = True
            bars_in_pos = 0

    return entries, exits