import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_atr": (5, 30, "int"),
    "k_exp": (1.2, 3.0, "float"),
    "center_frac": (0.10, 0.40, "float"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, n_atr, k_exp, center_frac, hold_bars):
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

    atr = tr.rolling(window=n_atr, min_periods=n_atr).mean()

    rng = (high - low).replace(0, np.nan)
    mid = (high + low) / 2.0
    close_dev = (close - mid).abs() / rng

    is_expansion = tr > (k_exp * atr)
    prev_is_expansion = is_expansion.shift(1).fillna(False).astype(bool)

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr"] = atr
    out["close_dev_frac"] = close_dev
    out["is_expansion"] = is_expansion
    out["prev_is_expansion"] = prev_is_expansion

    return out


def generate_signals(df, n_atr, k_exp, center_frac, hold_bars):
    ind = indicators(df, n_atr, k_exp, center_frac, hold_bars)

    tr = ind["true_range"]
    atr = ind["atr"]
    close_dev = ind["close_dev_frac"]
    is_expansion = ind["is_expansion"]
    prev_is_expansion = ind["prev_is_expansion"]

    close_centered = close_dev < center_frac

    entry_condition = (
        is_expansion
        & close_centered
        & (~prev_is_expansion)
        & atr.notna()
        & close_dev.notna()
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0
    entry_idx = None

    tr_vals = tr.values
    atr_vals = atr.values
    entry_cond_vals = entry_condition.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    i = 0
    while i < n:
        if not in_position:
            # signal computed on bar i (closed), entry happens on bar i+1 open
            if entry_cond_vals[i] and (i + 1) < n:
                entries_arr[i + 1] = True
                in_position = True
                bars_in_trade = 0
                entry_idx = i + 1
                i += 1
                continue
        else:
            bars_in_trade += 1
            vol_normalized = (
                not math.isnan(tr_vals[i])
                and not math.isnan(atr_vals[i])
                and tr_vals[i] < atr_vals[i]
            )
            hold_expired = bars_in_trade >= hold_bars
            if vol_normalized or hold_expired:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
                entry_idx = None
        i += 1

    if in_position and n > 0:
        exits_arr[n - 1] = True

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits