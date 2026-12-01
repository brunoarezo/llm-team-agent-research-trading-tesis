import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "pct": (10.0, 40.0, "float"),
    "ma_n": (10, 100, "int"),
    "lookback": (50, 300, "int"),
    "hold_max": (10, 120, "int"),
}


def _atr(df, atr_n):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(atr_n, min_periods=atr_n).mean()


def indicators(df, atr_n, pct, ma_n, lookback, hold_max):
    atr = _atr(df, atr_n)
    ma = df["close"].rolling(ma_n, min_periods=ma_n).mean()

    atr_pct_rank = atr.rolling(lookback, min_periods=lookback).apply(
        lambda x: (x < x[-1]).sum() / len(x) * 100.0, raw=True
    )
    atr_median = atr.rolling(lookback, min_periods=lookback).median()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["ma"] = ma
    out["atr_pct_rank"] = atr_pct_rank
    out["atr_median"] = atr_median
    out["above_ma"] = df["close"] > ma
    return out


def generate_signals(df, atr_n, pct, ma_n, lookback, hold_max):
    ind = indicators(df, atr_n, pct, ma_n, lookback, hold_max)

    entries_raw = (ind["atr_pct_rank"] <= pct) & ind["above_ma"]
    entries_raw = entries_raw.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_pos = False
    bars_in_pos = 0

    atr_vals = ind["atr"].values
    atr_med_vals = ind["atr_median"].values
    above_ma_vals = ind["above_ma"].values
    entries_raw_vals = entries_raw.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_pos:
            if entries_raw_vals[i]:
                entries_arr[i] = True
                in_pos = True
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            vol_reexpanded = (
                not np.isnan(atr_vals[i])
                and not np.isnan(atr_med_vals[i])
                and atr_vals[i] > atr_med_vals[i]
            )
            below_ma = not above_ma_vals[i]
            timeout = bars_in_pos >= hold_max

            if vol_reexpanded or below_ma or timeout:
                exits_arr[i] = True
                in_pos = False
                bars_in_pos = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits