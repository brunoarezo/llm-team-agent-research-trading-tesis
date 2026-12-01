import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ret_lookback": (5, 20, "int"),
    "ret_z": (-3.0, -0.5, "float"),
    "vol_lookback": (20, 150, "int"),
    "vol_pct": (40, 90, "float"),
    "hold_bars": (4, 20, "int"),
}


def indicators(df, ret_lookback, ret_z, vol_lookback, vol_pct, hold_bars):
    close = df["close"]

    ret = close.pct_change(ret_lookback)
    ret_sd = ret.rolling(vol_lookback).std()
    ret_zscore = ret / ret_sd

    bar_ret = close.pct_change()
    vol = bar_ret.rolling(vol_lookback).std()

    vol_rank = vol.rolling(500, min_periods=vol_lookback).apply(
        lambda x: (x <= x[-1]).mean() * 100.0, raw=True
    )

    sma = close.rolling(ret_lookback).mean()

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["ret_zscore"] = ret_zscore
    out["vol"] = vol
    out["vol_rank"] = vol_rank
    out["sma"] = sma
    return out


def generate_signals(df, ret_lookback, ret_z, vol_lookback, vol_pct, hold_bars):
    close = df["close"]
    ind = indicators(df, ret_lookback, ret_z, vol_lookback, vol_pct, hold_bars)

    cond_ret = ind["ret_zscore"] <= ret_z
    cond_vol = ind["vol_rank"] >= vol_pct
    raw_entry = (cond_ret & cond_vol).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    sma = ind["sma"]

    for i in range(n):
        if not in_position:
            if raw_entry.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
        else:
            bars_held = i - entry_idx
            sma_val = sma.iloc[i]
            close_val = close.iloc[i]
            reverted = (not pd.isna(sma_val)) and (close_val > sma_val)
            timed_out = bars_held >= hold_bars
            if reverted or timed_out:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1

    return entries, exits