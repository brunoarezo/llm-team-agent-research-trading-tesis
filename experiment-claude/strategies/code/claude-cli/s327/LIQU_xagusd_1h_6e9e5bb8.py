import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_v": (10, 60, "int"),
    "v_mult": (1.3, 3.5, "float"),
    "c_frac": (0.3, 0.8, "float"),
    "n_hold": (2, 20, "int"),
}


def indicators(df, n_v, v_mult, c_frac, n_hold):
    volume = df["volume"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]

    vol_avg = volume.rolling(window=n_v, min_periods=n_v).mean()
    vol_spike_ratio = volume / vol_avg

    bar_range = (high - low).replace(0, np.nan)
    lower_tail_frac = (close - low) / bar_range

    is_bearish = (close < open_).astype(float)

    out = pd.DataFrame(index=df.index)
    out["vol_avg"] = vol_avg
    out["vol_spike_ratio"] = vol_spike_ratio
    out["lower_tail_frac"] = lower_tail_frac
    out["is_bearish"] = is_bearish
    out["v_mult_threshold"] = v_mult
    out["c_frac_threshold"] = c_frac

    return out


def generate_signals(df, n_v, v_mult, c_frac, n_hold):
    ind = indicators(df, n_v, v_mult, c_frac, n_hold)

    volume_spike = ind["vol_spike_ratio"] > v_mult
    bearish_bar = df["close"] < df["open"]
    long_lower_tail = ind["lower_tail_frac"] > c_frac

    entries = (volume_spike & bearish_bar & long_lower_tail).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    high = df["high"].values
    entries_arr = entries.values

    entry_idx = -1
    entry_high = np.nan
    bars_in_trade = 0
    in_position = False

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            recovered = high[i] > entry_high
            timed_out = bars_in_trade >= n_hold
            if recovered or timed_out:
                exits.iloc[i] = True
                in_position = False
        if not in_position and entries_arr[i]:
            in_position = True
            entry_idx = i
            entry_high = high[i]
            bars_in_trade = 0

    return entries, exits