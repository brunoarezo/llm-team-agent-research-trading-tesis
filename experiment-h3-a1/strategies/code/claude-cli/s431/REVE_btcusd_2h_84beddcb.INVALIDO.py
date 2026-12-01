import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "casc_bars": (1, 8, "int"),
    "k_atr": (1.0, 4.5, "float"),
    "atr_len": (10, 150, "int"),
    "vol_mult": (1.2, 4.5, "float"),
    "vol_lb": (20, 250, "int"),
    "hold_bars": (2, 12, "int"),
}


def indicators(df, casc_bars, k_atr, atr_len, vol_mult, vol_lb, hold_bars):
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
    atr = tr.rolling(window=atr_len, min_periods=atr_len).mean()
    atr_ret = atr / prev_close

    # cumulative return over the last casc_bars bars (including current)
    casc_ret = close / close.shift(casc_bars) - 1.0

    # volume burst vs rolling median of past vol_lb bars (excluding current bar)
    vol_median = volume.shift(1).rolling(window=vol_lb, min_periods=vol_lb).median()
    vol_ratio = volume / vol_median

    bar_range = (high - low).replace(0.0, np.nan)
    close_pos = (close - low) / bar_range

    out = pd.DataFrame(index=df.index)
    out["atr_ret"] = atr_ret
    out["casc_ret"] = casc_ret
    out["casc_ret_atr_mult"] = casc_ret.abs() / atr_ret
    out["vol_ratio"] = vol_ratio
    out["close_pos"] = close_pos
    out["swing_low"] = low.rolling(window=casc_bars, min_periods=casc_bars).min()
    out["pre_swing_close"] = close.shift(casc_bars)

    return out


def generate_signals(df, casc_bars, k_atr, atr_len, vol_mult, vol_lb, hold_bars):
    close = df["close"]
    ind = indicators(df, casc_bars, k_atr, atr_len, vol_mult, vol_lb, hold_bars)

    cond_drop = (ind["casc_ret"] < 0) & (ind["casc_ret_atr_mult"] > k_atr)
    cond_vol = ind["vol_ratio"] > vol_mult
    cond_absorb = ind["close_pos"] > 0.5

    raw_entry = cond_drop & cond_vol & cond_absorb
    raw_entry = raw_entry.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    recovery_level = np.nan

    swing_low = ind["swing_low"]
    pre_swing_close = ind["pre_swing_close"]

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            recovered = False
            if not np.isnan(recovery_level):
                recovered = close.iloc[i] >= recovery_level
            if bars_held >= hold_bars or recovered:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                recovery_level = np.nan
            continue

        if raw_entry.iloc[i]:
            entries.iloc[i] = True
            in_position = True
            entry_idx = i
            sl = swing_low.iloc[i]
            psc = pre_swing_close.iloc[i]
            if not (np.isnan(sl) or np.isnan(psc)):
                recovery_level = sl + 0.5 * (psc - sl)
            else:
                recovery_level = np.nan

    return entries, exits