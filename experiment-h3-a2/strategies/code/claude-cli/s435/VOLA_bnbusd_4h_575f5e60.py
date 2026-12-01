import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_len": (5, 40, "int"),
    "significant_len": (5, 80, "int"),
    "arc_mult": (0.5, 5.0, "float"),
    "arc_mult_exit": (1.0, 5.0, "float"),
    "max_hold": (6, 120, "int"),
}


def _atr(df, atr_len):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    # Wilder smoothing (RMA)
    atr = tr.ewm(alpha=1.0 / atr_len, adjust=False, min_periods=atr_len).mean()
    return atr


def indicators(df, atr_len, significant_len, arc_mult, arc_mult_exit, max_hold):
    atr = _atr(df, atr_len)
    sig_low = df["low"].rolling(significant_len, min_periods=significant_len).min()
    entry_threshold = sig_low + arc_mult * atr

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["sig_low"] = sig_low
    out["entry_threshold"] = entry_threshold
    out["close"] = df["close"]
    return out


def generate_signals(df, atr_len, significant_len, arc_mult, arc_mult_exit, max_hold):
    close = df["close"]
    high = df["high"]
    atr = _atr(df, atr_len)
    sig_low = df["low"].rolling(significant_len, min_periods=significant_len).min()
    entry_threshold = sig_low + arc_mult * atr

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    running_high = -np.inf

    valid_close = close.to_numpy()
    valid_high = high.to_numpy()
    valid_atr = atr.to_numpy()
    valid_entry_thr = entry_threshold.to_numpy()

    for i in range(n):
        if not in_position:
            if (
                not np.isnan(valid_entry_thr[i])
                and not np.isnan(valid_atr[i])
                and valid_close[i] > valid_entry_thr[i]
            ):
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                running_high = valid_high[i]
        else:
            running_high = max(running_high, valid_high[i])
            bars_held = i - entry_idx
            atr_i = valid_atr[i]
            exit_vol = (
                not np.isnan(atr_i)
                and valid_close[i] < (running_high - arc_mult_exit * atr_i)
            )
            exit_time = bars_held >= max_hold
            if exit_vol or exit_time:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                running_high = -np.inf

    return entries, exits