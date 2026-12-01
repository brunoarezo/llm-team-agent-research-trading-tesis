import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (20, 60, "int"),
    "trend_n": (50, 150, "int"),
    "vol_mult": (1.0, 2.5, "float"),
    "exit_n": (5, 25, "int"),
    "hold_max": (10, 60, "int"),
}


def indicators(df, donchian_n, trend_n, vol_mult, exit_n, hold_max):
    close = df["close"]
    volume = df["volume"]

    donchian_high_prev = close.rolling(donchian_n).max().shift(1)
    trend_sma = close.rolling(trend_n).mean()
    vol_avg50 = volume.rolling(50).mean()
    exit_low_prev = close.rolling(exit_n).min().shift(1)

    out = pd.DataFrame(index=df.index)
    out["donchian_high_prev"] = donchian_high_prev
    out["trend_sma"] = trend_sma
    out["vol_avg50"] = vol_avg50
    out["vol_threshold"] = vol_avg50 * vol_mult
    out["exit_low_prev"] = exit_low_prev
    out["close"] = close
    out["volume"] = volume
    return out


def generate_signals(df, donchian_n, trend_n, vol_mult, exit_n, hold_max):
    ind = indicators(df, donchian_n, trend_n, vol_mult, exit_n, hold_max)

    close = df["close"]

    breakout = close > ind["donchian_high_prev"]
    trend_ok = close > ind["trend_sma"]
    vol_ok = ind["volume"] > ind["vol_threshold"]

    raw_entries = breakout & trend_ok & vol_ok
    raw_entries = raw_entries.fillna(False)

    raw_exit_signal = close < ind["exit_low_prev"]
    raw_exit_signal = raw_exit_signal.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_position = 0

    entries_arr = raw_entries.to_numpy()
    exit_signal_arr = raw_exit_signal.to_numpy()
    entries_out = np.zeros(len(df), dtype=bool)
    exits_out = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if not in_position:
            if entries_arr[i]:
                entries_out[i] = True
                in_position = True
                bars_in_position = 0
        else:
            bars_in_position += 1
            if exit_signal_arr[i] or bars_in_position >= hold_max:
                exits_out[i] = True
                in_position = False
                bars_in_position = 0

    entries = pd.Series(entries_out, index=df.index)
    exits = pd.Series(exits_out, index=df.index)

    return entries, exits