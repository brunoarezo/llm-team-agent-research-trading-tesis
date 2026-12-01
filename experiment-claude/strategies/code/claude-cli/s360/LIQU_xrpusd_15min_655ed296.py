import pandas as pd
import numpy as np

PARAM_SPACE = {
    "caida_bars": (2, 12, "int"),
    "umbral_caida": (1.0, 3.5, "float"),
    "vol_window": (10, 60, "int"),
    "mult_tics": (1.2, 4.0, "float"),
    "hold_bars": (4, 48, "int"),
}


def indicators(df, caida_bars, umbral_caida, vol_window, mult_tics, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ret1 = close.pct_change()
    std_ret = ret1.rolling(vol_window).std()

    cum_ret = close.pct_change(caida_bars)

    vol_median = volume.rolling(vol_window).median()
    vol_ratio = volume / vol_median

    rng = (high - low).replace(0, np.nan)
    close_pos = (close - low) / rng

    rolling_high_prev = high.shift(1).rolling(caida_bars).max()

    out = pd.DataFrame(index=df.index)
    out["cum_ret"] = cum_ret
    out["std_ret"] = std_ret
    out["vol_ratio"] = vol_ratio
    out["close_pos"] = close_pos
    out["rolling_high_prev"] = rolling_high_prev
    return out


def generate_signals(df, caida_bars, umbral_caida, vol_window, mult_tics, hold_bars):
    ind = indicators(df, caida_bars, umbral_caida, vol_window, mult_tics, hold_bars)

    cond_caida = ind["cum_ret"] < (-umbral_caida * ind["std_ret"])
    cond_tics = ind["vol_ratio"] > mult_tics
    cond_pos = ind["close_pos"] < (1.0 / 3.0)

    valid = ind["cum_ret"].notna() & ind["std_ret"].notna() & ind["vol_ratio"].notna() & ind["close_pos"].notna()

    signal_bar = cond_caida & cond_tics & cond_pos & valid

    entries = signal_bar.shift(1).fillna(False).astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    close = df["close"]
    rolling_high_prev = ind["rolling_high_prev"]

    in_position = False
    entry_idx = -1
    target_high = np.nan

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    rolling_high_arr = rolling_high_prev.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            if close_arr[i] > target_high or bars_held >= hold_bars:
                exits_arr[i] = True
                in_position = False
                target_high = np.nan

        if not in_position and entries_arr[i]:
            in_position = True
            entry_idx = i
            target_high = rolling_high_arr[i]
            if np.isnan(target_high):
                target_high = close_arr[i]

    exits = pd.Series(exits_arr, index=df.index)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits