import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_lookback": (20, 60, "int"),
    "k_std": (1.0, 3.0, "float"),
    "wick_frac": (0.25, 0.65, "float"),
    "vol_mult": (1.0, 2.5, "float"),
    "hold_bars": (1, 5, "int"),
}


def indicators(df, n_lookback, k_std, wick_frac, vol_mult, hold_bars):
    ret = df["close"].pct_change()
    roll_std = ret.rolling(n_lookback, min_periods=n_lookback).std()

    rng = (df["high"] - df["low"]).replace(0.0, np.nan)
    lower_wick = np.minimum(df["open"], df["close"]) - df["low"]
    lower_wick_frac = lower_wick / rng
    close_pos = (df["close"] - df["low"]) / rng

    avg_vol = df["volume"].rolling(n_lookback, min_periods=n_lookback).mean()
    vol_ratio = df["volume"] / avg_vol

    out = pd.DataFrame(
        {
            "bar_return": ret,
            "roll_std": roll_std,
            "lower_wick_frac": lower_wick_frac,
            "close_pos": close_pos,
            "vol_ratio": vol_ratio,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_lookback, k_std, wick_frac, vol_mult, hold_bars):
    ind = indicators(df, n_lookback, k_std, wick_frac, vol_mult, hold_bars)

    day = pd.Series(df.index.normalize(), index=df.index)
    bar_num = day.groupby(day).cumcount()
    day_size = day.groupby(day).transform("size")
    is_first_bar = bar_num == 0
    is_last_bar = bar_num == (day_size - 1)

    close_pos_thresh = 0.6

    signal_bar = (
        (~is_first_bar)
        & (ind["bar_return"] < -k_std * ind["roll_std"])
        & (ind["lower_wick_frac"] > wick_frac)
        & (ind["close_pos"] > close_pos_thresh)
        & (ind["vol_ratio"] > vol_mult)
    ).fillna(False)

    entries = signal_bar.shift(1).fillna(False)
    entries = entries & (~is_first_bar)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entries_arr = entries.to_numpy()
    close_arr = df["close"].to_numpy()
    high_arr = df["high"].to_numpy()
    is_last_arr = is_last_bar.to_numpy()

    in_position = False
    entry_i = -1
    signal_high_val = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_i
            exit_now = False
            if close_arr[i] > signal_high_val:
                exit_now = True
            elif bars_held >= hold_bars:
                exit_now = True
            elif is_last_arr[i]:
                exit_now = True
            if exit_now:
                exits.iloc[i] = True
                in_position = False

        if (not in_position) and entries_arr[i]:
            in_position = True
            entry_i = i
            signal_high_val = high_arr[i - 1] if i - 1 >= 0 else high_arr[i]

    if in_position and entry_i >= 0:
        exits.iloc[n - 1] = True

    entries = entries & (~exits)

    return entries, exits