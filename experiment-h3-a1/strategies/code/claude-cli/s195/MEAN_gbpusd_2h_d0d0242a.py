import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_fast": (2, 6, "int"),
    "vol_n": (10, 40, "int"),
    "tick_ratio": (0.5, 1.0, "float"),
    "ma_n": (20, 100, "int"),
    "hold_max": (3, 15, "int"),
}


def indicators(df, vol_fast, vol_n, tick_ratio, ma_n, hold_max):
    close = df["close"]
    volume = df["volume"]

    down1 = close < close.shift(1)
    down2 = close.shift(1) < close.shift(2)
    down3 = close.shift(2) < close.shift(3)
    three_down_closes = (down1 & down2 & down3).astype(float)

    vol_fast_ma = volume.rolling(vol_fast).mean()
    vol_base_ma = volume.rolling(vol_n).mean()
    vol_threshold = tick_ratio * vol_base_ma.shift(1)
    mechanical_flow = (vol_fast_ma < vol_threshold).astype(float)

    price_ma = close.rolling(ma_n).mean()
    above_context_ma = (close > price_ma).astype(float)

    out = pd.DataFrame(index=df.index)
    out["three_down_closes"] = three_down_closes
    out["vol_fast_ma"] = vol_fast_ma
    out["vol_base_ma"] = vol_base_ma
    out["vol_threshold"] = vol_threshold
    out["mechanical_flow"] = mechanical_flow
    out["price_ma"] = price_ma
    out["above_context_ma"] = above_context_ma
    out["hold_max"] = hold_max
    return out


def generate_signals(df, vol_fast, vol_n, tick_ratio, ma_n, hold_max):
    close = df["close"]
    volume = df["volume"]

    down1 = close < close.shift(1)
    down2 = close.shift(1) < close.shift(2)
    down3 = close.shift(2) < close.shift(3)
    three_down_closes = down1 & down2 & down3

    vol_fast_ma = volume.rolling(vol_fast).mean()
    vol_base_ma = volume.rolling(vol_n).mean()
    vol_threshold = tick_ratio * vol_base_ma.shift(1)
    mechanical_flow = vol_fast_ma < vol_threshold

    price_ma = close.rolling(ma_n).mean()
    above_context_ma = close > price_ma

    entry_signal = three_down_closes & mechanical_flow & above_context_ma
    entry_signal = entry_signal.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    reference_close = np.nan

    n = len(df)
    close_vals = close.values
    signal_vals = entry_signal.values

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            if close_vals[i] > reference_close or bars_held >= hold_max:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                reference_close = np.nan
            continue

        if signal_vals[i]:
            entries.iloc[i] = True
            in_position = True
            entry_idx = i
            reference_close = close_vals[i]

    return entries, exits