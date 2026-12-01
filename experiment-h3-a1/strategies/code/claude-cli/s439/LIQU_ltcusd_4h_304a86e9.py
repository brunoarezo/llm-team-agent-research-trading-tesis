import pandas as pd
import numpy as np

PARAM_SPACE = {
    "drop_bars": (2, 8, "int"),
    "drop_atr": (1.0, 3.0, "float"),
    "vol_mult": (1.1, 2.5, "float"),
    "target_atr": (0.5, 2.0, "float"),
    "max_hold": (4, 24, "int"),
}


def indicators(df, drop_bars, drop_atr, vol_mult, target_atr, max_hold):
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
    atr = tr.rolling(window=50, min_periods=50).mean()

    cum_return = close / close.shift(drop_bars) - 1.0

    drop_threshold = -drop_atr * (atr / close)

    vol_ma = volume.rolling(window=50, min_periods=50).mean()
    vol_ratio = volume / vol_ma

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["cum_return"] = cum_return
    out["drop_threshold"] = drop_threshold
    out["vol_ratio"] = vol_ratio
    out["cascade"] = (cum_return < drop_threshold) & (vol_ratio > vol_mult)
    return out


def generate_signals(df, drop_bars, drop_atr, vol_mult, target_atr, max_hold):
    ind = indicators(df, drop_bars, drop_atr, vol_mult, target_atr, max_hold)
    close = df["close"]
    atr = ind["atr"]
    cascade = ind["cascade"].fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = 0.0
    target_price = 0.0
    bars_held = 0

    valid = atr.notna()

    for i in range(n):
        if not in_position:
            if valid.iloc[i] and bool(cascade.iloc[i]):
                entries.iloc[i] = True
                in_position = True
                entry_price = close.iloc[i]
                target_price = entry_price + target_atr * atr.iloc[i]
                bars_held = 0
        else:
            bars_held += 1
            hit_target = close.iloc[i] >= target_price
            timed_out = bars_held >= max_hold
            if hit_target or timed_out:
                exits.iloc[i] = True
                in_position = False
                entry_price = 0.0
                target_price = 0.0
                bars_held = 0

    return entries, exits