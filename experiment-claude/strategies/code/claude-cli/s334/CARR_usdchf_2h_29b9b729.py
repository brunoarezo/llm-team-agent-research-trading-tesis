import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_len": (7, 30, "int"),
    "pct": (15.0, 45.0, "float"),
    "lookback": (150, 450, "int"),
    "trend_len": (80, 250, "int"),
    "hold_max": (5, 25, "int"),
}


def _atr(df, atr_len):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(atr_len, min_periods=atr_len).mean()


def indicators(df, atr_len, pct, lookback, trend_len, hold_max):
    atr = _atr(df, atr_len)

    atr_pct_rank = atr.rolling(lookback, min_periods=lookback).apply(
        lambda x: (x < x[-1]).sum() / len(x) * 100.0, raw=True
    )
    atr_median = atr.rolling(lookback, min_periods=lookback).median()
    sma_trend = df["close"].rolling(trend_len, min_periods=trend_len).mean()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_pct_rank"] = atr_pct_rank
    out["atr_median"] = atr_median
    out["sma_trend"] = sma_trend
    out["compression"] = (atr_pct_rank <= pct).astype(float)
    out["uptrend"] = (df["close"] > sma_trend).astype(float)
    return out


def generate_signals(df, atr_len, pct, lookback, trend_len, hold_max):
    ind = indicators(df, atr_len, pct, lookback, trend_len, hold_max)

    valid = ind["atr_pct_rank"].notna() & ind["sma_trend"].notna() & ind["atr_median"].notna()

    entries_raw = valid & (ind["atr_pct_rank"] <= pct) & (df["close"] > ind["sma_trend"])
    exit_cond_raw = valid & (ind["atr"] > ind["atr_median"])

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    entries_arr = entries_raw.to_numpy()
    exit_arr = exit_cond_raw.to_numpy()
    entries_out = np.zeros(n, dtype=bool)
    exits_out = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entries_arr[i]:
                entries_out[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            if exit_arr[i] or bars_held >= hold_max:
                exits_out[i] = True
                in_position = False
                bars_held = 0

    entries = pd.Series(entries_out, index=df.index)
    exits = pd.Series(exits_out, index=df.index)

    return entries, exits