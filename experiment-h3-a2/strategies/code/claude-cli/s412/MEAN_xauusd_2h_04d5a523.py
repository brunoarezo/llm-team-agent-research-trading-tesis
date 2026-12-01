import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ma_win": (80, 550, "int"),
    "n_down": (2, 7, "int"),
    "k_atr": (0.5, 2.5, "float"),
    "pos_max": (0.15, 0.65, "float"),
    "target_atr": (0.6, 2.0, "float"),
}

HOLD_MAX = 15


def indicators(df, ma_win, n_down, k_atr, pos_max, target_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    eps = 1e-9

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(14, min_periods=14).mean()

    ma = close.rolling(ma_win, min_periods=ma_win).mean()

    ret_down = close / close.shift(n_down) - 1.0
    thresh = -k_atr * atr / close

    bar_pos = (close - low) / (high - low + eps)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["ma"] = ma
    out["ret_down"] = ret_down
    out["thresh"] = thresh
    out["bar_pos"] = bar_pos
    out["regime_up"] = close > ma
    out["fall_trigger"] = ret_down < thresh
    out["no_absorb"] = bar_pos < pos_max
    return out


def generate_signals(df, ma_win, n_down, k_atr, pos_max, target_atr):
    close = df["close"]
    ind = indicators(df, ma_win, n_down, k_atr, pos_max, target_atr)

    atr = ind["atr"]
    ma = ind["ma"]
    regime_up = ind["regime_up"]
    fall_trigger = ind["fall_trigger"]
    no_absorb = ind["no_absorb"]

    valid = atr.notna() & ma.notna()

    raw_entry = valid & regime_up & fall_trigger & no_absorb
    entry_signal = raw_entry.shift(1).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_pos = False
    entry_price = np.nan
    entry_atr = np.nan
    bars_in_pos = 0

    close_vals = close.values
    ma_vals = ma.values
    atr_vals = atr.values
    entry_sig_vals = entry_signal.values

    for i in range(n):
        if not in_pos:
            if entry_sig_vals[i]:
                entries.iloc[i] = True
                in_pos = True
                entry_price = close_vals[i]
                entry_atr = atr_vals[i]
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            c = close_vals[i]
            m = ma_vals[i]
            hit_target = (not np.isnan(entry_atr)) and (c >= entry_price + target_atr * entry_atr)
            hit_hold = bars_in_pos >= HOLD_MAX
            hit_tail = (not np.isnan(m)) and (c < m)

            if hit_target or hit_hold or hit_tail:
                exits.iloc[i] = True
                in_pos = False
                entry_price = np.nan
                entry_atr = np.nan
                bars_in_pos = 0

    return entries, exits