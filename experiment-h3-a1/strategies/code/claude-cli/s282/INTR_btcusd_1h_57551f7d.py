import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_lookback": (10, 60, "int"),
    "act_max": (0.4, 0.9, "float"),
    "ret_lookback": (2, 6, "int"),
    "hold_bars": (2, 12, "int"),
    "act_exit": (0.8, 1.3, "float"),
}


def indicators(df, vol_lookback, act_max, ret_lookback, hold_bars, act_exit):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    vol_ma = volume.rolling(vol_lookback, min_periods=vol_lookback).mean()
    act = volume / vol_ma

    rng = (high - low).replace(0, np.nan)
    close_pos = (close - low) / rng
    lower_half = close_pos < 0.5

    ret_window = close.pct_change(ret_lookback)

    out = pd.DataFrame(index=df.index)
    out["act"] = act
    out["close_pos"] = close_pos
    out["lower_half"] = lower_half.astype(float)
    out["ret_window"] = ret_window
    return out


def generate_signals(df, vol_lookback, act_max, ret_lookback, hold_bars, act_exit):
    ind = indicators(df, vol_lookback, act_max, ret_lookback, hold_bars, act_exit)
    act = ind["act"]
    lower_half = ind["lower_half"] > 0.5
    ret_window = ind["ret_window"]

    entries_raw = (act < act_max) & lower_half & (ret_window < 0)
    entries_raw = entries_raw.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if not in_position:
            if entries_raw.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            act_val = act.iloc[i]
            act_recovered = (not pd.isna(act_val)) and (act_val > act_exit)
            if bars_in_trade >= hold_bars or act_recovered:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0

    return entries, exits