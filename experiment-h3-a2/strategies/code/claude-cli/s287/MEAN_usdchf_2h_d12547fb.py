import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (10, 60, "int"),
    "k": (1.0, 3.5, "float"),
    "rsi_n": (5, 30, "int"),
    "rsi_max": (25.0, 55.0, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, ma_n, k, rsi_n, rsi_max, hold_max):
    close = df["close"]

    ma = close.rolling(ma_n).mean()
    sd = close.rolling(ma_n).std()
    lower_band = ma - k * sd

    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1.0 / rsi_n, adjust=False, min_periods=rsi_n).mean()
    avg_loss = loss.ewm(alpha=1.0 / rsi_n, adjust=False, min_periods=rsi_n).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    rsi = rsi.fillna(50.0)

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["sd"] = sd
    out["lower_band"] = lower_band
    out["rsi"] = rsi
    return out


def generate_signals(df, ma_n, k, rsi_n, rsi_max, hold_max):
    close = df["close"]
    ind = indicators(df, ma_n, k, rsi_n, rsi_max, hold_max)

    below_band = close < ind["lower_band"]
    prev_below = below_band.shift(1).fillna(False)
    first_cross = below_band & (~prev_below)

    entries = first_cross & (ind["rsi"] < rsi_max)
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    close_vals = close.values
    ma_vals = ind["ma"].values
    entries_vals = entries.values
    exits_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held += 1
            reached_mean = (
                not np.isnan(ma_vals[i]) and close_vals[i] >= ma_vals[i]
            )
            if reached_mean or bars_held >= hold_max:
                exits_vals[i] = True
                in_position = False
                bars_held = 0
        if not in_position and entries_vals[i]:
            in_position = True
            bars_held = 0

    exits = pd.Series(exits_vals, index=df.index)

    return entries, exits