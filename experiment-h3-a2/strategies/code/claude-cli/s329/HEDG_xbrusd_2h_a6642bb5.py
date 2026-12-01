import pandas as pd
import numpy as np

PARAM_SPACE = {
    "drop_bars": (3, 15, "int"),
    "atr_len": (10, 40, "int"),
    "atr_mult": (0.8, 3.0, "float"),
    "range_expand_mult": (0.8, 1.5, "float"),
    "hold_max": (5, 40, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr


def indicators(df, drop_bars, atr_len, atr_mult, range_expand_mult, hold_max):
    tr = _true_range(df)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()

    close_ref = df["close"].shift(drop_bars)
    drop_amount = close_ref - df["close"]
    drop_in_atr = drop_amount / atr

    range_ratio = tr / atr

    rolling_high_prev = df["close"].shift(1).rolling(drop_bars, min_periods=drop_bars).max()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["true_range"] = tr
    out["close_ref"] = close_ref
    out["drop_amount"] = drop_amount
    out["drop_in_atr"] = drop_in_atr
    out["range_ratio"] = range_ratio
    out["rolling_high_prev"] = rolling_high_prev
    return out


def generate_signals(df, drop_bars, atr_len, atr_mult, range_expand_mult, hold_max):
    ind = indicators(df, drop_bars, atr_len, atr_mult, range_expand_mult, hold_max)

    drop_condition = ind["drop_in_atr"] > atr_mult
    expansion_condition = ind["true_range"] > (ind["range_ratio"].notna() * 0 + ind["atr"] * range_expand_mult)

    entries = drop_condition & expansion_condition
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    target_high = np.nan

    close_vals = df["close"].values
    atr_vals = ind["atr"].values
    rolling_high_vals = ind["rolling_high_prev"].values
    entries_vals = entries.values

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            recovery_target = entry_price + atr_mult * (atr_vals[entry_idx] if not np.isnan(atr_vals[entry_idx]) else 0.0) * 0.5

            exit_now = False
            if not np.isnan(target_high) and close_vals[i] > target_high:
                exit_now = True
            if close_vals[i] >= recovery_target:
                exit_now = True
            if bars_held >= hold_max:
                exit_now = True

            if exit_now:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                target_high = np.nan
            continue

        if entries_vals[i]:
            in_position = True
            entry_idx = i
            entry_price = close_vals[i]
            target_high = rolling_high_vals[i]

    entries = entries & (~exits)
    return entries, exits