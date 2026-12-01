import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_mult": (0.3, 1.0, "float"),
    "drop_atr": (0.5, 3.0, "float"),
    "drop_bars": (2, 15, "int"),
    "max_hold": (4, 30, "int"),
}


def indicators(df, vol_mult, drop_atr, drop_bars, max_hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(14, min_periods=14).mean()

    vol_median = volume.rolling(100, min_periods=100).median()
    vol_ratio = volume / vol_median

    drop_move = close - close.shift(drop_bars)
    drop_in_atr = -drop_move / atr

    rolling_low_close = close.rolling(drop_bars, min_periods=drop_bars).min()
    is_lowest_close = (close <= rolling_low_close)

    ref_close = close.shift(drop_bars)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["vol_ratio"] = vol_ratio
    out["drop_in_atr"] = drop_in_atr
    out["is_lowest_close"] = is_lowest_close.astype(float)
    out["ref_close"] = ref_close
    return out


def generate_signals(df, vol_mult, drop_atr, drop_bars, max_hold):
    ind = indicators(df, vol_mult, drop_atr, drop_bars, max_hold)
    close = df["close"]

    low_vol = ind["vol_ratio"] < vol_mult
    strong_drop = ind["drop_in_atr"] >= drop_atr
    lowest_close = ind["is_lowest_close"] > 0.5

    valid = ind["atr"].notna() & ind["vol_ratio"].notna() & ind["ref_close"].notna()

    entries = (low_vol & strong_drop & lowest_close & valid).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    ref_close = ind["ref_close"]

    entry_idx_list = np.flatnonzero(entries.values)
    close_vals = close.values
    ref_vals = ref_close.values

    for i in entry_idx_list:
        target = ref_vals[i]
        if np.isnan(target):
            continue
        end = min(i + max_hold, n - 1)
        exit_pos = end
        for j in range(i + 1, end + 1):
            if close_vals[j] >= target:
                exit_pos = j
                break
        exits.iloc[exit_pos] = True

    return entries, exits