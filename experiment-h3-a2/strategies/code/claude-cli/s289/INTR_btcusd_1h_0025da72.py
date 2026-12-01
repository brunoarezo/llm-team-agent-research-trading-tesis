import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (0, 23, "int"),
    "win_len": (2, 8, "int"),
    "sma_trend": (20, 200, "int"),
    "ret_n": (3, 20, "int"),
    "hold_bars": (2, 12, "int"),
}


def indicators(df, hora_entrada, win_len, sma_trend, ret_n, hold_bars):
    close = df["close"]

    sma = close.rolling(window=sma_trend, min_periods=sma_trend).mean()
    trend_strength = close - sma

    ret_window = close.pct_change(periods=ret_n)

    hour = df.index.hour
    win_len_c = int(win_len) % 24
    if win_len_c == 0:
        win_len_c = 1
    end_hour = (int(hora_entrada) + win_len_c) % 24
    if int(hora_entrada) < end_hour:
        in_window = (hour >= int(hora_entrada)) & (hour < end_hour)
    else:
        in_window = (hour >= int(hora_entrada)) | (hour < end_hour)
    in_window = pd.Series(in_window, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma
    out["trend_strength"] = trend_strength
    out["ret_window"] = ret_window
    out["in_window"] = in_window.astype(float)

    return out


def generate_signals(df, hora_entrada, win_len, sma_trend, ret_n, hold_bars):
    ind = indicators(df, hora_entrada, win_len, sma_trend, ret_n, hold_bars)

    close = df["close"]

    trend_up = close > ind["sma_trend"]
    dip = ind["ret_window"] < 0
    in_window = ind["in_window"] > 0.5

    valid = ind["sma_trend"].notna() & ind["ret_window"].notna()

    raw_entry = in_window & trend_up & dip & valid

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    hold = int(hold_bars)
    in_position = False
    bars_left = 0

    raw_entry_vals = raw_entry.values

    for i in range(n):
        if in_position:
            bars_left -= 1
            if bars_left <= 0:
                exits.iloc[i] = True
                in_position = False
        else:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_left = hold

    if in_position:
        exits.iloc[n - 1] = True

    return entries, exits