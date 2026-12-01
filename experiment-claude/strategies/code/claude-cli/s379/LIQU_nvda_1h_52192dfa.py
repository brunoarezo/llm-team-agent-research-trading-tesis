import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_down": (2, 5, "int"),
    "ma_len": (10, 40, "int"),
    "k_sigma": (1.0, 3.5, "float"),
    "hold_max": (2, 10, "int"),
}


def indicators(df, n_down, ma_len, k_sigma, hold_max):
    close = df["close"]
    open_ = df["open"]

    sma = close.rolling(ma_len).mean()
    std = close.rolling(ma_len).std()
    lower_band = sma - k_sigma * std

    down_bar = (close < open_).astype(int)
    consecutive_down = down_bar.groupby((down_bar != down_bar.shift()).cumsum()).cumsum()
    consecutive_down = consecutive_down.where(down_bar == 1, 0)

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["std"] = std
    out["lower_band"] = lower_band
    out["consecutive_down"] = consecutive_down
    out["close"] = close
    return out


def generate_signals(df, n_down, ma_len, k_sigma, hold_max):
    ind = indicators(df, n_down, ma_len, k_sigma, hold_max)
    close = df["close"]

    raw_entry = (ind["consecutive_down"] >= n_down) & (close < ind["lower_band"])
    raw_entry = raw_entry.fillna(False)

    cross_up_sma = close > ind["sma"]
    cross_up_sma = cross_up_sma.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_position = 0

    for i in range(n):
        if not in_position:
            if raw_entry.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_position = 0
        else:
            bars_in_position += 1
            if cross_up_sma.iloc[i] or bars_in_position >= hold_max:
                exits.iloc[i] = True
                in_position = False
                bars_in_position = 0

    return entries, exits