import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k": (5, 30, "int"),
    "n": (30, 150, "int"),
    "pctl": (10.0, 50.0, "float"),
    "vol_mult": (1.2, 3.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, k, n, pctl, vol_mult, hold_max):
    k = int(k)
    n = int(n)
    hold_max = int(hold_max)

    high = df["high"]
    low = df["low"]
    close = df["close"]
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

    atr_k = tr.rolling(window=k, min_periods=k).mean()
    atr_threshold = atr_k.rolling(window=n, min_periods=n).quantile(pctl / 100.0)

    rolling_high_k = high.rolling(window=k, min_periods=k).max()
    rolling_low_k = low.rolling(window=k, min_periods=k).min()

    prev_rolling_high_k = rolling_high_k.shift(1)
    prev_rolling_low_k = rolling_low_k.shift(1)

    vol_mean_n = volume.rolling(window=n, min_periods=n).mean()
    vol_ratio = volume / vol_mean_n

    is_compressed = atr_k.shift(1) < atr_threshold.shift(1)
    breaks_high = close > prev_rolling_high_k
    volume_confirms = vol_ratio > vol_mult

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr_k"] = atr_k
    out["atr_threshold_pctl"] = atr_threshold
    out["rolling_high_k"] = rolling_high_k
    out["rolling_low_k"] = rolling_low_k
    out["vol_ratio"] = vol_ratio
    out["is_compressed"] = is_compressed.astype(float)
    out["breaks_high"] = breaks_high.astype(float)
    out["volume_confirms"] = volume_confirms.astype(float)

    return out


def generate_signals(df, k, n, pctl, vol_mult, hold_max):
    k = int(k)
    n = int(n)
    hold_max = int(hold_max)

    ind = indicators(df, k, n, pctl, vol_mult, hold_max)

    setup = (
        ind["is_compressed"].astype(bool)
        & ind["breaks_high"].astype(bool)
        & ind["volume_confirms"].astype(bool)
    )

    entries = setup.shift(1, fill_value=False)
    entries = entries.fillna(False).astype(bool)

    rolling_low_k = ind["rolling_low_k"]
    close = df["close"]

    n_bars = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    for i in range(n_bars):
        if in_position:
            bars_held += 1
            low_exit = pd.notna(rolling_low_k.iloc[i]) and close.iloc[i] < rolling_low_k.iloc[i]
            time_exit = bars_held >= hold_max
            if low_exit or time_exit:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0

        if not in_position and entries.iloc[i]:
            in_position = True
            bars_held = 0

    entries = entries & ~exits

    return entries, exits