import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (10, 40, "int"),
    "k_sigma": (1.0, 3.0, "float"),
    "atr_n": (5, 30, "int"),
    "comp_mult": (0.5, 1.2, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, ma_n, k_sigma, atr_n, comp_mult, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma = close.rolling(ma_n).mean()
    std = close.rolling(ma_n).std()
    lower_band = sma - k_sigma * std

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n).mean()
    atr_sma = atr.rolling(100).mean()

    rolling_low = low.rolling(atr_n).min()
    is_new_low = low <= rolling_low

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["std"] = std
    out["lower_band"] = lower_band
    out["atr"] = atr
    out["atr_sma"] = atr_sma
    out["comp_threshold"] = comp_mult * atr_sma
    out["rolling_low"] = rolling_low
    out["is_new_low"] = is_new_low.astype(float)

    return out


def generate_signals(df, ma_n, k_sigma, atr_n, comp_mult, hold_max):
    close = df["close"]
    low = df["low"]

    ind = indicators(df, ma_n, k_sigma, atr_n, comp_mult, hold_max)

    sma = ind["sma"]
    lower_band = ind["lower_band"]
    atr = ind["atr"]
    comp_threshold = ind["comp_threshold"]
    rolling_low = ind["rolling_low"]

    extension_down = close < lower_band
    regime_compressed = atr < comp_threshold
    new_low_materialized = low <= rolling_low

    valid = sma.notna() & lower_band.notna() & atr.notna() & comp_threshold.notna() & rolling_low.notna()

    entries = extension_down & regime_compressed & new_low_materialized & valid
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    sma_arr = sma.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            reverted = (not np.isnan(sma_arr[i])) and (close_arr[i] > sma_arr[i])
            timed_out = bars_in_trade >= hold_max
            if reverted or timed_out:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
                continue

        if not in_position and entries_arr[i]:
            in_position = True
            bars_in_trade = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits