import pandas as pd
import numpy as np

PARAM_SPACE = {
    "drop_atr": (0.5, 3.0, "float"),
    "atr_win": (5, 30, "int"),
    "vol_mult": (1.2, 4.0, "float"),
    "vol_win": (10, 60, "int"),
    "hold_max": (4, 60, "int"),
}


def indicators(df, drop_atr, atr_win, vol_mult, vol_win, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_win, min_periods=atr_win).mean()

    ret_2bar = close / close.shift(2) - 1.0

    vol_median = volume.rolling(vol_win, min_periods=vol_win).median()
    vol_ratio = volume / vol_median

    bar_range = (high - low).replace(0, np.nan)
    close_pos = (close - low) / bar_range

    drop_threshold = -drop_atr * (atr / close.shift(2))

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["ret_2bar"] = ret_2bar
    out["drop_threshold"] = drop_threshold
    out["vol_ratio"] = vol_ratio
    out["close_pos"] = close_pos
    out["hold_max"] = hold_max
    return out


def generate_signals(df, drop_atr, atr_win, vol_mult, vol_win, hold_max):
    ind = indicators(df, drop_atr, atr_win, vol_mult, vol_win, hold_max)

    ret_2bar = ind["ret_2bar"]
    drop_threshold = ind["drop_threshold"]
    vol_ratio = ind["vol_ratio"]
    close_pos = ind["close_pos"]

    drop_cond = ret_2bar < drop_threshold
    vol_cond = vol_ratio > vol_mult
    pos_cond = close_pos < (1.0 / 3.0)

    raw_entry = drop_cond & vol_cond & pos_cond
    raw_entry = raw_entry.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_high = np.nan
    bars_held = 0

    high = df["high"]
    close = df["close"]

    idx = df.index
    for i in range(len(idx)):
        if not in_position:
            if raw_entry.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                entry_high = high.iloc[i]
                bars_held = 0
        else:
            bars_held += 1
            exit_now = False
            if close.iloc[i] > entry_high:
                exit_now = True
            elif bars_held >= hold_max:
                exit_now = True

            if exit_now:
                exits.iloc[i] = True
                in_position = False
                entry_high = np.nan
                bars_held = 0

    return entries, exits