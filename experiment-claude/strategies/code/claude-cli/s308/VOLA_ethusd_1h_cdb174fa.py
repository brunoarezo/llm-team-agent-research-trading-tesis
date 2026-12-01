import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "drop_n": (5, 30, "int"),
    "k_drop": (1.0, 4.0, "float"),
    "vol_mult": (1.2, 4.0, "float"),
    "k_target": (0.5, 3.0, "float"),
}


def indicators(df, atr_n, drop_n, k_drop, vol_mult, k_target):
    high = df["high"]
    low = df["low"]
    close = df["close"]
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
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    rolling_high = high.rolling(drop_n, min_periods=drop_n).max()
    drop = rolling_high - close
    drop_atr = drop / atr

    vol_ma = volume.rolling(50, min_periods=50).mean()
    vol_ratio = volume / vol_ma

    close_off_low = close - low

    out = pd.DataFrame(
        {
            "atr": atr,
            "rolling_high": rolling_high,
            "drop": drop,
            "drop_atr": drop_atr,
            "vol_ma": vol_ma,
            "vol_ratio": vol_ratio,
            "close_off_low": close_off_low,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_n, drop_n, k_drop, vol_mult, k_target):
    close = df["close"]
    low = df["low"]

    ind = indicators(df, atr_n, drop_n, k_drop, vol_mult, k_target)
    atr = ind["atr"]
    drop_atr = ind["drop_atr"]
    vol_ratio = ind["vol_ratio"]
    close_off_low = ind["close_off_low"]

    valid = atr.notna() & drop_atr.notna() & vol_ratio.notna()

    entries = (
        valid
        & (drop_atr > k_drop)
        & (vol_ratio > vol_mult)
        & (close_off_low > 0)
        & (close > low)
    )
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_close = np.nan
    entry_atr = np.nan
    bars_held = 0

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    atr_arr = atr.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    hold_max = max(int(drop_n), 1) * 3

    for i in range(n):
        if in_position:
            bars_held += 1
            target = entry_close + k_target * entry_atr
            if close_arr[i] > target or bars_held >= hold_max:
                exits_arr[i] = True
                in_position = False
                entry_close = np.nan
                entry_atr = np.nan
                bars_held = 0
                continue

        if not in_position and entries_arr[i]:
            in_position = True
            entry_close = close_arr[i]
            entry_atr = atr_arr[i]
            bars_held = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits