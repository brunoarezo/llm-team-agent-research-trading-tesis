import pandas as pd
import numpy as np

PARAM_SPACE = {
    "roc_window": (4, 30, "int"),
    "atr_mult": (1.0, 3.5, "float"),
    "vol_window": (40, 260, "int"),
    "hold_bars": (4, 30, "int"),
}


def indicators(df, roc_window, atr_mult, vol_window, hold_bars):
    close = df["close"]

    roc = close.pct_change(roc_window)
    ret1 = close.pct_change(1)
    vol = ret1.rolling(vol_window).std()
    threshold = -atr_mult * vol * np.sqrt(roc_window)

    bullish_bar = (df["close"] - df["open"]) > 0
    ref_level = close.shift(roc_window)

    out = pd.DataFrame(index=df.index)
    out["roc"] = roc
    out["vol"] = vol
    out["threshold"] = threshold
    out["bullish_bar"] = bullish_bar.astype(float)
    out["ref_level"] = ref_level

    return out


def generate_signals(df, roc_window, atr_mult, vol_window, hold_bars):
    close = df["close"]

    roc = close.pct_change(roc_window)
    ret1 = close.pct_change(1)
    vol = ret1.rolling(vol_window).std()
    threshold = -atr_mult * vol * np.sqrt(roc_window)

    bullish_bar = (df["close"] - df["open"]) > 0
    ref_level = close.shift(roc_window)

    valid = roc.notna() & threshold.notna()

    entries = valid & (roc < threshold) & bullish_bar

    recovered = close >= ref_level

    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0
    entry_idx = -1

    entries_arr = entries.values
    recovered_arr = recovered.values
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if in_position:
            bars_in_pos += 1
            if recovered_arr[i] or bars_in_pos >= hold_bars:
                exits_arr[i] = True
                in_position = False
                bars_in_pos = 0
        if not in_position and entries_arr[i]:
            in_position = True
            bars_in_pos = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits