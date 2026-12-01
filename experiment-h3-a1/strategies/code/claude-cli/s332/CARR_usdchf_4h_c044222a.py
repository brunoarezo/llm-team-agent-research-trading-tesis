import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_larga": (80, 300, "int"),
    "pull_win": (10, 40, "int"),
    "atr_win": (7, 28, "int"),
    "pull_max": (0.5, 3.0, "float"),
    "max_hold": (10, 60, "int"),
}


def indicators(df, ma_larga, pull_win, atr_win, pull_max, max_hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma_long = close.rolling(ma_larga).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_win).mean()

    roll_min = close.rolling(pull_win).min()
    roll_max_prev = close.rolling(pull_win).max().shift(1)

    pullback_atr = (close - roll_min) / atr

    out = pd.DataFrame(index=df.index)
    out["ma_long"] = ma_long
    out["atr"] = atr
    out["roll_min"] = roll_min
    out["roll_max_prev"] = roll_max_prev
    out["pullback_atr"] = pullback_atr
    out["structure_up"] = close > ma_long
    out["bullish_bar"] = close > df["open"]
    return out


def generate_signals(df, ma_larga, pull_win, atr_win, pull_max, max_hold):
    close = df["close"]
    open_ = df["open"]

    ind = indicators(df, ma_larga, pull_win, atr_win, pull_max, max_hold)

    structure_up = close > ind["ma_long"]
    pullback_ok = ind["pullback_atr"] < pull_max
    bullish_bar = close > open_

    valid = ind["ma_long"].notna() & ind["atr"].notna() & ind["roll_min"].notna()

    entries = structure_up & pullback_ok & bullish_bar & valid
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    target_max = np.nan

    for i in range(n):
        if not in_position:
            if entries.iloc[i]:
                in_position = True
                entry_idx = i
                target_max = ind["roll_max_prev"].iloc[i]
        else:
            bars_held = i - entry_idx
            structure_broken = not bool(structure_up.iloc[i]) if not pd.isna(ind["ma_long"].iloc[i]) else False
            target_hit = (not pd.isna(target_max)) and (close.iloc[i] > target_max)
            time_stop = bars_held >= max_hold

            if structure_broken or target_hit or time_stop:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                target_max = np.nan

    return entries, exits