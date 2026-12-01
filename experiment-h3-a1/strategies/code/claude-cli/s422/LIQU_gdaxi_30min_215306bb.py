import pandas as pd
import numpy as np

PARAM_SPACE = {
    "drop_atr": (0.5, 3.0, "float"),
    "atr_len": (10, 80, "int"),
    "close_pos": (0.1, 0.6, "float"),
    "vol_mult": (1.2, 4.0, "float"),
    "hold_max": (2, 16, "int"),
}


def _atr(df, atr_len):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()
    return atr


def indicators(df, drop_atr, atr_len, close_pos, vol_mult, hold_max):
    atr = _atr(df, atr_len)
    prev_close = df["close"].shift(1)

    drop = (prev_close - df["low"]) / atr

    bar_range = (df["high"] - df["low"]).replace(0, np.nan)
    close_position = (df["close"] - df["low"]) / bar_range

    vol_ma = df["volume"].rolling(50, min_periods=50).mean()
    vol_ratio = df["volume"] / vol_ma

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["prev_close"] = prev_close
    out["drop_atr_ratio"] = drop
    out["close_position"] = close_position
    out["vol_ma"] = vol_ma
    out["vol_ratio"] = vol_ratio
    return out


def generate_signals(df, drop_atr, atr_len, close_pos, vol_mult, hold_max):
    ind = indicators(df, drop_atr, atr_len, close_pos, vol_mult, hold_max)

    cond_drop = ind["drop_atr_ratio"] > drop_atr
    cond_pos = ind["close_position"] > close_pos
    cond_vol = ind["vol_ratio"] > vol_mult

    entries = (cond_drop & cond_pos & cond_vol).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    close = df["close"]
    prev_close = ind["prev_close"]

    in_pos = False
    entry_idx = -1
    target_close = np.nan

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    prev_close_arr = prev_close.to_numpy()

    exit_mask = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_pos:
            bars_held = i - entry_idx
            if close_arr[i] > target_close or bars_held >= hold_max:
                exit_mask[i] = True
                in_pos = False

        if not in_pos and entries_arr[i]:
            in_pos = True
            entry_idx = i
            target_close = prev_close_arr[i]

    exits = pd.Series(exit_mask, index=df.index)

    return entries, exits