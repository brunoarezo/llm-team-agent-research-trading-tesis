import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "pre_ny_bars": (6, 16, "int"),
    "drop_atr": (0.3, 2.0, "float"),
    "hold_bars": (1, 8, "int"),
    "atr_len": (10, 50, "int"),
}


def _atr_pct(df, atr_len):
    high = df["high"]
    low = df["low"]
    close = df["close"]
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
    atr_pct = atr / close * 100.0
    return atr_pct


def indicators(df, pre_ny_bars, drop_atr, hold_bars, atr_len):
    close = df["close"]
    ref_close = close.shift(pre_ny_bars)
    ret_fino = close / ref_close - 1.0
    atr_pct = _atr_pct(df, atr_len)
    threshold = -drop_atr * (atr_pct / 100.0)

    out = pd.DataFrame(index=df.index)
    out["ret_fino"] = ret_fino
    out["atr_pct"] = atr_pct
    out["threshold"] = threshold
    out["ref_close"] = ref_close
    return out


def generate_signals(df, pre_ny_bars, drop_atr, hold_bars, atr_len):
    ind = indicators(df, pre_ny_bars, drop_atr, hold_bars, atr_len)
    ret_fino = ind["ret_fino"]
    threshold = ind["threshold"]
    ref_close = ind["ref_close"]
    close = df["close"]

    valid = ret_fino.notna() & threshold.notna()
    raw_entries = valid & (ret_fino <= threshold)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    n = len(df)
    in_position = False
    entry_idx = -1
    entry_ref_close = np.nan

    raw_entries_arr = raw_entries.to_numpy()
    close_arr = close.to_numpy()
    ref_close_arr = ref_close.to_numpy()

    for i in range(n):
        if not in_position:
            if raw_entries_arr[i]:
                entries.iat[i] = True
                in_position = True
                entry_idx = i
                entry_ref_close = ref_close_arr[i]
        else:
            bars_since_entry = i - entry_idx
            recovered = (
                not np.isnan(entry_ref_close) and close_arr[i] >= entry_ref_close
            )
            if bars_since_entry >= hold_bars or recovered:
                exits.iat[i] = True
                in_position = False
                entry_idx = -1
                entry_ref_close = np.nan

    return entries, exits