import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "ret_thr": (0.5, 3.0, "float"),
    "vol_n": (5, 30, "int"),
    "vol_mult": (1.2, 4.0, "float"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, atr_n, ret_thr, vol_n, vol_mult, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    bar_return = close - prev_close
    ret_in_atr = bar_return / atr

    vol_avg_prev = volume.shift(1).rolling(vol_n, min_periods=vol_n).mean()
    vol_ratio = volume / vol_avg_prev

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["bar_return"] = bar_return
    out["ret_in_atr"] = ret_in_atr
    out["vol_avg_prev"] = vol_avg_prev
    out["vol_ratio"] = vol_ratio
    return out


def generate_signals(df, atr_n, ret_thr, vol_n, vol_mult, hold_bars):
    ind = indicators(df, atr_n, ret_thr, vol_n, vol_mult, hold_bars)

    capitulation = (ind["ret_in_atr"] < -ret_thr) & (ind["vol_ratio"] > vol_mult)
    capitulation = capitulation.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_bar_high = np.nan
    bars_in_pos = 0
    in_position = False

    close = df["close"].values
    high = df["high"].values
    n = len(df)
    cap = capitulation.values

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            if close[i] > entry_bar_high or bars_in_pos >= hold_bars:
                exits.iloc[i] = True
                in_position = False
                entry_bar_high = np.nan
                bars_in_pos = 0
            continue

        if cap[i]:
            entries.iloc[i] = True
            in_position = True
            entry_bar_high = high[i]
            bars_in_pos = 0

    return entries, exits