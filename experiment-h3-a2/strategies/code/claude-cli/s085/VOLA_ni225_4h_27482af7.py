import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (7, 25, "int"),
    "n_lookback": (30, 150, "int"),
    "pct_bajo": (10.0, 35.0, "float"),
    "sma_len": (20, 100, "int"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, atr_n, n_lookback, pct_bajo, sma_len, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    atr = tr.ewm(alpha=1.0 / atr_n, min_periods=atr_n, adjust=False).mean()

    roll_pct = atr.rolling(n_lookback, min_periods=n_lookback).apply(
        lambda x: (x < x[-1]).sum() / len(x) * 100.0, raw=True
    )
    roll_median = atr.rolling(n_lookback, min_periods=n_lookback).median()

    sma = close.rolling(sma_len, min_periods=sma_len).mean()

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr"] = atr
    out["atr_pct_rank"] = roll_pct
    out["atr_median"] = roll_median
    out["sma"] = sma
    return out


def generate_signals(df, atr_n, n_lookback, pct_bajo, sma_len, hold_max):
    ind = indicators(df, atr_n, n_lookback, pct_bajo, sma_len, hold_max)

    close = df["close"]
    atr = ind["atr"]
    pct_rank = ind["atr_pct_rank"]
    median = ind["atr_median"]
    sma = ind["sma"]

    compressed = pct_rank < pct_bajo
    compressed_2bars = compressed & compressed.shift(1).fillna(False)
    uptrend = close > sma

    entries = compressed_2bars & uptrend
    entries = entries.fillna(False)

    valid = atr.notna() & pct_rank.notna() & median.notna() & sma.notna()
    entries = entries & valid

    n = len(df)
    exits = pd.Series(False, index=df.index)

    vol_normalized = (atr > median).fillna(False)

    in_position = False
    bars_in_trade = 0
    entries_arr = entries.to_numpy()
    vol_norm_arr = vol_normalized.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if vol_norm_arr[i] or bars_in_trade >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
                continue
        if not in_position and entries_arr[i]:
            in_position = True
            bars_in_trade = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits