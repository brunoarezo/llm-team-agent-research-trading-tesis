import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (20, 80, "int"),
    "k_entry": (1.2, 3.0, "float"),
    "max_tr_mult": (1.0, 3.0, "float"),
    "atr_n": (7, 28, "int"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, ma_n, k_entry, max_tr_mult, atr_n, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    ma = close.rolling(ma_n).mean()
    sd = close.rolling(ma_n).std()
    lower_band = ma - k_entry * sd

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["sd"] = sd
    out["lower_band"] = lower_band
    out["tr"] = tr
    out["atr"] = atr
    out["tr_atr_ratio"] = tr / atr
    return out


def generate_signals(df, ma_n, k_entry, max_tr_mult, atr_n, hold_max):
    close = df["close"]
    ind = indicators(df, ma_n, k_entry, max_tr_mult, atr_n, hold_max)

    ma = ind["ma"]
    lower_band = ind["lower_band"]
    tr = ind["tr"]
    atr = ind["atr"]

    prev_close = close.shift(1)
    prev_lower_band = lower_band.shift(1)

    crossed_down = (close < lower_band) & (prev_close >= prev_lower_band)
    controlled_range = tr <= max_tr_mult * atr

    valid = ma.notna() & lower_band.notna() & atr.notna() & prev_lower_band.notna()

    entries = crossed_down & controlled_range & valid
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    ma_arr = ma.to_numpy()

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            back_to_ma = (not np.isnan(ma_arr[i])) and close_arr[i] >= ma_arr[i]
            timed_out = bars_in_trade >= hold_max
            if back_to_ma or timed_out:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0
                continue

        if (not in_position) and entries_arr[i]:
            in_position = True
            bars_in_trade = 0

    return entries, exits