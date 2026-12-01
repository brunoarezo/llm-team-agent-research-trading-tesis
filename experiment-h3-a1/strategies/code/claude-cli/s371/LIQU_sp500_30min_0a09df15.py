import pandas as pd
import numpy as np

PARAM_SPACE = {
    "drop_len": (2, 8, "int"),
    "atr_len": (10, 40, "int"),
    "drop_mult": (1.0, 3.5, "float"),
    "vol_mult": (1.2, 3.5, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, drop_len, atr_len, drop_mult, vol_mult, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()

    cum_return = close / close.shift(drop_len) - 1.0
    drop_threshold = -drop_mult * (atr / close)

    vol_ma = volume.rolling(atr_len, min_periods=atr_len).mean()
    vol_ratio = volume / vol_ma

    bar_range = (high - low).replace(0.0, np.nan)
    close_position = (close - low) / bar_range

    rolling_high_drop = high.rolling(drop_len, min_periods=drop_len).max()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["cum_return"] = cum_return
    out["drop_threshold"] = drop_threshold
    out["vol_ratio"] = vol_ratio
    out["close_position"] = close_position
    out["rolling_high_drop"] = rolling_high_drop
    return out


def generate_signals(df, drop_len, atr_len, drop_mult, vol_mult, hold_max):
    ind = indicators(df, drop_len, atr_len, drop_mult, vol_mult, hold_max)

    close = df["close"]

    sell_imbalance = ind["cum_return"] < ind["drop_threshold"]
    volume_spike = ind["vol_ratio"] > vol_mult
    exhaustion = ind["close_position"] > (2.0 / 3.0)

    valid = (
        ind["atr"].notna()
        & ind["cum_return"].notna()
        & ind["vol_ratio"].notna()
        & ind["close_position"].notna()
    )

    entries = sell_imbalance & volume_spike & exhaustion & valid
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    drop_high = np.nan

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    rolling_high_arr = ind["rolling_high_drop"].to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entries_arr[i]:
                in_position = True
                entry_idx = i
                drop_high = rolling_high_arr[i]
        else:
            bars_held = i - entry_idx
            recovered = (not np.isnan(drop_high)) and (close_arr[i] > drop_high)
            timed_out = bars_held >= hold_max
            if recovered or timed_out:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1
                drop_high = np.nan

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits