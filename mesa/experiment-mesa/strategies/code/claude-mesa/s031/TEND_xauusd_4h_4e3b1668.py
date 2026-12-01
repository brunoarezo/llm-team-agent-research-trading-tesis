import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "k": (5, 30, "int"),
    "p": (0.2, 0.6, "float"),
    "h": (3, 15, "int"),
    "tgt": (1.0, 5.0, "float"),
}


def indicators(df, k, p, h, tgt):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    prev_high = high.shift(1)
    prev_low = low.shift(1)

    up_move = high - prev_high
    down_move = prev_low - low

    dm_plus_raw = up_move.where(up_move > 0, 0.0)
    dm_minus_raw = down_move.where(down_move > 0, 0.0)

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    dm_plus_sum = dm_plus_raw.rolling(window=k, min_periods=k).sum()
    dm_minus_sum = dm_minus_raw.rolling(window=k, min_periods=k).sum()
    tr_sum = tr.rolling(window=k, min_periods=k).sum()
    tr_mean = tr_sum / k

    net_move = close - close.shift(k)

    dm_diff = dm_plus_sum - dm_minus_sum

    out = pd.DataFrame(index=df.index)
    out["dm_plus_sum"] = dm_plus_sum
    out["dm_minus_sum"] = dm_minus_sum
    out["dm_diff"] = dm_diff
    out["tr_sum"] = tr_sum
    out["tr_mean"] = tr_mean
    out["net_move"] = net_move
    out["directional_ok"] = dm_diff >= (p * tr_sum)
    out["advance_ok"] = net_move >= (1.5 * tr_mean)
    out["target_level"] = close + tgt * tr_mean
    return out


def generate_signals(df, k, p, h, tgt):
    ind = indicators(df, k, p, h, tgt)

    tr_sum = ind["tr_sum"]
    dm_diff = ind["dm_diff"]
    net_move = ind["net_move"]
    tr_mean = ind["tr_mean"]

    valid = tr_sum.notna() & net_move.notna() & (tr_sum > 0) & (tr_mean > 0)

    directional_ok = dm_diff >= (p * tr_sum)
    advance_ok = net_move >= (1.5 * tr_mean)

    is_midnight = df.index.hour == 0
    not_midnight = ~is_midnight

    raw_entry = valid & directional_ok & advance_ok & not_midnight

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"].values
    high = df["high"].values
    low = df["low"].values
    prev_close_arr = df["close"].shift(1).values
    hours = df.index.hour.values

    target_level_arr = ind["target_level"].values
    raw_entry_arr = raw_entry.values

    in_position = False
    entry_idx = -1
    target_price = np.nan

    for i in range(n):
        if not in_position:
            if raw_entry_arr[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                target_price = target_level_arr[i]
        else:
            bars_held = i - entry_idx
            hit_target = close[i] >= target_price
            hit_horizon = bars_held >= h
            if hit_target or hit_horizon:
                if hours[i] == 0:
                    # defer exit to next bar close (04:00), handled next iteration
                    continue
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                target_price = np.nan
            elif bars_held > h:
                # safety: if horizon already passed while waiting for 04:00
                if hours[i] != 0:
                    exits.iloc[i] = True
                    in_position = False
                    entry_idx = -1
                    target_price = np.nan

    return entries, exits