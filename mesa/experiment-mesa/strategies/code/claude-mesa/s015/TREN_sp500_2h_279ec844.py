import pandas as pd
import numpy as np

PARAM_SPACE = {
    "w_anchor": (10, 80, "int"),
    "k_pos": (0.6, 0.98, "float"),
    "m_trail": (4, 20, "int"),
    "hold_mult": (3, 10, "int"),
}


def indicators(df, w_anchor, k_pos, m_trail, hold_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rng = high - low
    close_pos = (close - low) / rng.replace(0.0, np.nan)

    anchor_ma = close.shift(1).rolling(window=w_anchor, min_periods=w_anchor).mean()

    hour = df.index.hour
    is_entry_hour = pd.Series(hour == 16, index=df.index)
    is_operable = pd.Series(hour != 0, index=df.index)

    op_idx = df.index[is_operable.values]
    low_op = low.loc[op_idx]
    trail_min_op = low_op.shift(1).rolling(window=m_trail, min_periods=m_trail).min()
    trail_min_low = trail_min_op.reindex(df.index).ffill()

    op_count = is_operable.astype(int).cumsum()

    out = pd.DataFrame(index=df.index)
    out["close_pos"] = close_pos
    out["anchor_ma"] = anchor_ma
    out["is_entry_hour"] = is_entry_hour
    out["is_operable"] = is_operable
    out["trail_min_low"] = trail_min_low
    out["op_count"] = op_count
    return out


def generate_signals(df, w_anchor, k_pos, m_trail, hold_mult):
    ind = indicators(df, w_anchor, k_pos, m_trail, hold_mult)

    close = df["close"]
    close_pos = ind["close_pos"]
    anchor_ma = ind["anchor_ma"]
    is_entry_hour = ind["is_entry_hour"]
    is_operable = ind["is_operable"]
    trail_min_low = ind["trail_min_low"]
    op_count = ind["op_count"]

    entry_cond = (is_entry_hour & (close_pos >= k_pos) & (close > anchor_ma)).fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    entry_cond_vals = entry_cond.values
    is_operable_vals = is_operable.values
    trail_min_low_vals = trail_min_low.values
    op_count_vals = op_count.values
    close_vals = close.values

    hold_limit = hold_mult * m_trail

    in_position = False
    entry_op_count = 0

    for i in range(n):
        if in_position and is_operable_vals[i]:
            bars_elapsed = op_count_vals[i] - entry_op_count
            tmin = trail_min_low_vals[i]
            stop_hit = (not np.isnan(tmin)) and (close_vals[i] < tmin)
            time_hit = bars_elapsed >= hold_limit
            if stop_hit or time_hit:
                exits[i] = True
                in_position = False
                continue

        if (not in_position) and entry_cond_vals[i]:
            entries[i] = True
            in_position = True
            entry_op_count = op_count_vals[i]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits