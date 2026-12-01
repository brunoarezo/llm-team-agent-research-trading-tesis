import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dow_target": (0, 4, "int"),
    "hora_ini": (0, 20, "int"),
    "win_h": (2, 8, "int"),
    "lookback": (3, 20, "int"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, dow_target, hora_ini, win_h, lookback, hold_bars):
    close = df["close"]

    ret_lookback = close.pct_change(periods=lookback)

    max_lookback = close.rolling(window=lookback, min_periods=lookback).max()
    max_lookback_prev = max_lookback.shift(1)

    dow = pd.Series(df.index.dayofweek, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    hora_fin = (hora_ini + win_h) % 24
    if hora_fin > hora_ini:
        in_window = (hour >= hora_ini) & (hour < hora_fin)
    else:
        in_window = (hour >= hora_ini) | (hour < hora_fin)

    is_target_day = dow == dow_target

    out = pd.DataFrame(index=df.index)
    out["ret_lookback"] = ret_lookback
    out["max_lookback_prev"] = max_lookback_prev
    out["dow"] = dow
    out["hour"] = hour
    out["in_window"] = in_window.astype(float)
    out["is_target_day"] = is_target_day.astype(float)
    out["close"] = close
    return out


def generate_signals(df, dow_target, hora_ini, win_h, lookback, hold_bars):
    ind = indicators(df, dow_target, hora_ini, win_h, lookback, hold_bars)
    close = df["close"]

    weak_prior = ind["ret_lookback"] < 0

    in_window = ind["in_window"] > 0.5
    is_target_day = ind["is_target_day"] > 0.5

    candidate = in_window & is_target_day & weak_prior

    day_id = df.index.normalize()
    day_id_series = pd.Series(day_id, index=df.index)
    day_changed = day_id_series.ne(day_id_series.shift(1))

    active_block = is_target_day & in_window
    block_start = active_block & (~active_block.shift(1, fill_value=False))

    is_first_in_window_today = pd.Series(False, index=df.index)
    current_block_had_entry = False
    prev_block_active = False
    for i in range(len(df)):
        if not active_block.iloc[i]:
            prev_block_active = False
            current_block_had_entry = False
            continue
        if not prev_block_active:
            current_block_had_entry = False
        prev_block_active = True
        if candidate.iloc[i] and not current_block_had_entry:
            is_first_in_window_today.iloc[i] = True
            current_block_had_entry = True

    entries = is_first_in_window_today & candidate
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    entry_idx_list = np.where(entries.values)[0]

    max_lb_prev = ind["max_lookback_prev"]

    for idx in entry_idx_list:
        target_level = max_lb_prev.iloc[idx]
        exit_idx = min(idx + hold_bars, n - 1)
        if not np.isnan(target_level):
            for j in range(idx + 1, min(idx + hold_bars, n - 1) + 1):
                if close.iloc[j] > target_level:
                    exit_idx = j
                    break
        exits.iloc[exit_idx] = True

    return entries, exits