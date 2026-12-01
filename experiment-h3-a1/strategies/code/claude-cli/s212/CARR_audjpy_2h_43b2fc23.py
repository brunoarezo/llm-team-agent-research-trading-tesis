import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_slow": (30, 150, "int"),
    "pullback_lookback": (10, 60, "int"),
    "pull_min": (0.05, 0.30, "float"),
    "pull_max": (0.35, 0.65, "float"),
    "hold_bars": (10, 80, "int"),
}


def indicators(df, ma_slow, pullback_lookback, pull_min, pull_max, hold_bars):
    close = df["close"]

    ma = close.rolling(ma_slow).mean()
    ma_ref = ma.shift(ma_slow)
    ma_slope_up = ma > ma_ref

    roll_high = close.rolling(pullback_lookback).max()
    roll_low = close.rolling(pullback_lookback).min()
    rng = roll_high - roll_low
    safe_rng = rng.replace(0, np.nan)
    pullback_frac = (roll_high - close) / safe_rng
    pullback_frac = pullback_frac.fillna(0.0)

    above_ma = close > ma

    out = pd.DataFrame(index=df.index)
    out["ma_slow"] = ma
    out["ma_ref"] = ma_ref
    out["ma_slope_up"] = ma_slope_up.astype(float)
    out["roll_high"] = roll_high
    out["roll_low"] = roll_low
    out["pullback_frac"] = pullback_frac
    out["above_ma"] = above_ma.astype(float)
    return out


def generate_signals(df, ma_slow, pullback_lookback, pull_min, pull_max, hold_bars):
    ind = indicators(df, ma_slow, pullback_lookback, pull_min, pull_max, hold_bars)

    valid = ind["ma_ref"].notna() & ind["roll_high"].notna()

    shallow_pullback = (ind["pullback_frac"] >= pull_min) & (ind["pullback_frac"] <= pull_max)

    entry_cond = (
        (ind["ma_slope_up"] > 0.5)
        & shallow_pullback
        & (ind["above_ma"] > 0.5)
        & valid
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"]
    ma = ind["ma_slow"]

    in_position = False
    entry_idx = -1

    entry_cond_arr = entry_cond.to_numpy()
    close_arr = close.to_numpy()
    ma_arr = ma.to_numpy()

    for i in range(n):
        if not in_position:
            if entry_cond_arr[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
        else:
            bars_held = i - entry_idx
            broke_structure = (not np.isnan(ma_arr[i])) and (close_arr[i] < ma_arr[i])
            time_exit = bars_held >= hold_bars
            if broke_structure or time_exit:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1

    return entries, exits