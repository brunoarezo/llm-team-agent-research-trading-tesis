import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "drop_atr": (1.0, 4.0, "float"),
    "atr_window": (10, 100, "int"),
    "vol_mult": (1.2, 4.0, "float"),
    "hold_bars": (1, 12, "int"),
}


def indicators(df, drop_atr, atr_window, vol_mult, hold_bars):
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

    atr = tr.rolling(window=atr_window, min_periods=atr_window).mean()
    # ATR usada para evaluar la barra actual se calcula con info previa (shift 1)
    atr_prev = atr.shift(1)

    ret_2bar = close / close.shift(2) - 1.0

    vol_median_50 = volume.rolling(window=50, min_periods=50).median()

    drop_threshold = -drop_atr * (atr_prev / close.shift(2))

    vol_ratio = volume / vol_median_50

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_prev"] = atr_prev
    out["ret_2bar"] = ret_2bar
    out["drop_threshold"] = drop_threshold
    out["vol_median_50"] = vol_median_50
    out["vol_ratio"] = vol_ratio

    return out


def generate_signals(df, drop_atr, atr_window, vol_mult, hold_bars):
    close = df["close"]
    high = df["high"]

    ind = indicators(df, drop_atr, atr_window, vol_mult, hold_bars)

    ret_2bar = ind["ret_2bar"]
    drop_threshold = ind["drop_threshold"]
    vol_ratio = ind["vol_ratio"]

    cond_drop = ret_2bar <= drop_threshold
    cond_vol = vol_ratio >= vol_mult

    entries = (cond_drop & cond_vol).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())

    for idx in entry_idx:
        entry_high = high.iloc[idx]
        exit_idx = min(idx + hold_bars, n - 1)

        resolved = False
        for j in range(idx + 1, exit_idx + 1):
            if close.iloc[j] > entry_high:
                exits.iloc[j] = True
                resolved = True
                break

        if not resolved:
            exits.iloc[exit_idx] = True

    return entries, exits