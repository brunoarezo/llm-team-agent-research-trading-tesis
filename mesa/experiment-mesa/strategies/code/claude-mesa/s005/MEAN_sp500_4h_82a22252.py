import pandas as pd
import numpy as np

PARAM_SPACE = {
    "anchor_len": (10, 50, "int"),
    "disloc_atr": (1.5, 3.0, "float"),
    "rebound_atr": (2.2, 3.5, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr


def _is_util(df):
    idx = df.index
    if hasattr(idx, "hour"):
        return idx.hour != 0
    return pd.Series(True, index=idx)


def indicators(df, anchor_len, disloc_atr, rebound_atr):
    util_mask = _is_util(df)
    sub = df.loc[util_mask]

    anchor = sub["close"].rolling(anchor_len, min_periods=anchor_len).mean()

    tr = _true_range(sub)
    atr = tr.rolling(20, min_periods=20).mean()
    atr_prev = atr.shift(1)

    gap = anchor - sub["close"]
    gap_max10 = gap.rolling(10, min_periods=10).max()

    out = pd.DataFrame(index=df.index)
    out["anchor"] = anchor.reindex(df.index)
    out["atr_prev"] = atr_prev.reindex(df.index)
    out["gap"] = gap.reindex(df.index)
    out["gap_max10"] = gap_max10.reindex(df.index)
    out["is_util"] = util_mask

    return out


def generate_signals(df, anchor_len, disloc_atr, rebound_atr):
    ind = indicators(df, anchor_len, disloc_atr, rebound_atr)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    is_util = ind["is_util"]
    gap = ind["gap"]
    gap_max10 = ind["gap_max10"]
    atr_prev = ind["atr_prev"]

    # Candidate entry condition (evaluated only on utility bars)
    cond_disloc = gap >= (disloc_atr * atr_prev)
    cond_deepest = gap >= gap_max10
    raw_entry_signal = is_util & cond_disloc & cond_deepest & gap.notna() & gap_max10.notna() & atr_prev.notna()

    position_open = False
    entry_price = 0.0
    entry_atr = 0.0
    bars_in_trade = 0

    close_vals = df["close"]

    for i in range(n):
        if not is_util.iloc[i]:
            continue

        if position_open:
            bars_in_trade += 1
            c = close_vals.iloc[i]
            target_price = entry_price + rebound_atr * entry_atr
            stop_price = entry_price - 2.0 * entry_atr

            hit_target = c >= target_price
            hit_stop = c <= stop_price
            hit_time = bars_in_trade >= 24

            if hit_target or hit_stop or hit_time:
                exits.iloc[i] = True
                position_open = False
                entry_price = 0.0
                entry_atr = 0.0
                bars_in_trade = 0
            continue

        if raw_entry_signal.iloc[i]:
            a = atr_prev.iloc[i]
            if pd.notna(a) and a > 0:
                entries.iloc[i] = True
                position_open = True
                entry_price = close_vals.iloc[i]
                entry_atr = a
                bars_in_trade = 0

    return entries, exits