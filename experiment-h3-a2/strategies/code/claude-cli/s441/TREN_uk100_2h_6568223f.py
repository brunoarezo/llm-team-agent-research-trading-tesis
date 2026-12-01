import pandas as pd
import numpy as np

PARAM_SPACE = {
    "channel_len": (15, 150, "int"),
    "slope_len": (3, 30, "int"),
    "exit_buffer": (0.0, 0.004, "float"),
}


def indicators(df, channel_len, slope_len, exit_buffer):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_high = high.shift(1)
    prev_low = low.shift(1)

    rolling_max = prev_high.rolling(window=channel_len, min_periods=channel_len).max()
    rolling_min = prev_low.rolling(window=channel_len, min_periods=channel_len).min()

    midline = (rolling_max + rolling_min) / 2.0
    midline_prev = midline.shift(slope_len)
    midline_slope_up = midline > midline_prev

    upper_band = midline * (1 + exit_buffer)
    lower_band = midline * (1 - exit_buffer)

    out = pd.DataFrame(index=df.index)
    out["rolling_max"] = rolling_max
    out["rolling_min"] = rolling_min
    out["midline"] = midline
    out["midline_prev"] = midline_prev
    out["midline_slope_up"] = midline_slope_up
    out["upper_band"] = upper_band
    out["lower_band"] = lower_band
    out["close"] = close
    return out


def generate_signals(df, channel_len, slope_len, exit_buffer):
    ind = indicators(df, channel_len, slope_len, exit_buffer)

    close = df["close"]
    midline = ind["midline"]
    midline_slope_up = ind["midline_slope_up"]
    upper_band = ind["upper_band"]
    lower_band = ind["lower_band"]

    valid = midline.notna() & ind["midline_prev"].notna()

    entries = valid & (close > upper_band) & midline_slope_up
    exits = valid & ((close < lower_band) | (~midline_slope_up))

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits