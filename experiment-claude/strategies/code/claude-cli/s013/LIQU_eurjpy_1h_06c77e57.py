import pandas as pd
import numpy as np

PARAM_SPACE = {
    "streak_min": (2, 6, "int"),
    "vol_mult": (1.0, 4.0, "float"),
    "drop_min": (0.3, 3.0, "float"),
    "hold_bars": (3, 40, "int"),
    "stop_mult": (0.5, 3.0, "float"),
}

_VOL_LEN = 20
_ATR_LEN = 14


def _build(df):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    bearish = close < open_
    grp = (~bearish).cumsum()

    streak_raw = bearish.astype(int).groupby(grp).cumsum()
    first_open_raw = open_.groupby(grp).transform("first")
    low_min_raw = low.groupby(grp).cummin()
    ref_close_raw = close.shift(1).groupby(grp).transform("first")

    streak = streak_raw.shift(1)
    first_open_ref = first_open_raw.shift(1)
    low_min_ref = low_min_raw.shift(1)
    ref_close = ref_close_raw.shift(1)

    close_prev = close.shift(1)
    vol_prev = volume.shift(1)
    vol_med = volume.shift(1).rolling(_VOL_LEN).median()
    atr = (high - low).shift(1).rolling(_ATR_LEN).mean()

    drop = (ref_close - close_prev) / atr

    out = pd.DataFrame(index=df.index)
    out["streak"] = streak
    out["vol_prev"] = vol_prev
    out["vol_med"] = vol_med
    out["atr"] = atr
    out["drop"] = drop
    out["first_open_ref"] = first_open_ref
    out["low_min_ref"] = low_min_ref
    return out


def indicators(df, streak_min, vol_mult, drop_min, hold_bars, stop_mult):
    return _build(df)


def generate_signals(df, streak_min, vol_mult, drop_min, hold_bars, stop_mult):
    ind = _build(df)

    entry_cond = (
        (ind["streak"] >= streak_min)
        & (ind["vol_prev"] > vol_mult * ind["vol_med"])
        & (ind["drop"] > drop_min)
    ).fillna(False).to_numpy()

    close_arr = df["close"].to_numpy()
    first_open_arr = ind["first_open_ref"].to_numpy()
    low_min_arr = ind["low_min_ref"].to_numpy()
    atr_arr = ind["atr"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0
    e_first_open = np.nan
    e_low_min = np.nan
    e_atr = np.nan

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            c = close_arr[i]
            do_exit = False
            if c > e_first_open:
                do_exit = True
            elif bars_in_trade >= hold_bars:
                do_exit = True
            elif not np.isnan(e_atr) and c < (e_low_min - stop_mult * e_atr):
                do_exit = True
            if do_exit:
                exits[i] = True
                in_position = False
        else:
            if entry_cond[i]:
                entries[i] = True
                in_position = True
                bars_in_trade = 0
                e_first_open = first_open_arr[i]
                e_low_min = low_min_arr[i]
                e_atr = atr_arr[i]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits