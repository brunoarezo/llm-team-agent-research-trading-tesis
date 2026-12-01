import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "w": (5, 20, "int"),
    "margen_atr": (0.5, 1.5, "float"),
    "hold": (1, 3, "int"),
}

DIA_HOURS = [16, 18, 20, 22]
NOCHE_HOURS = [2, 4, 6, 8, 10, 12, 14]


def _intra_return(df):
    return df["close"] / df["open"] - 1.0


def _daily_block_sums(df, hours):
    r = _intra_return(df)
    mask = df.index.hour.isin(hours)
    r_masked = r.where(mask)
    day_key = df.index.normalize()
    grouped = r_masked.groupby(day_key).sum(min_count=1)
    return grouped


def _true_range_daily(df):
    day_key = df.index.normalize()
    daily_high = df["high"].groupby(day_key).max()
    daily_low = df["low"].groupby(day_key).min()
    daily_close = df["close"].groupby(day_key).last()
    prev_close = daily_close.shift(1)
    tr = pd.concat(
        [
            daily_high - daily_low,
            (daily_high - prev_close).abs(),
            (daily_low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr, daily_close


def indicators(df, w, margen_atr, hold):
    dia_day = _daily_block_sums(df, DIA_HOURS)
    noche_day = _daily_block_sums(df, NOCHE_HOURS)

    dia_day_closed = dia_day.shift(1)
    noche_day_closed = noche_day.shift(1)

    dia_w = dia_day_closed.rolling(window=w, min_periods=w).mean()
    noche_w = noche_day_closed.rolling(window=w, min_periods=w).mean()

    tr_daily, close_daily = _true_range_daily(df)
    tr_daily_closed = tr_daily.shift(1)
    close_daily_closed = close_daily.shift(1)
    atr20 = tr_daily_closed.rolling(window=20, min_periods=20).mean()
    atr_norm = atr20 / close_daily_closed

    diff_day = dia_w - noche_w
    threshold_day = margen_atr * atr_norm / math.sqrt(w)

    day_key = df.index.normalize()
    diff = diff_day.reindex(day_key).to_numpy()
    threshold = threshold_day.reindex(day_key).to_numpy()

    diff_s = pd.Series(diff, index=df.index)
    threshold_s = pd.Series(threshold, index=df.index)

    is_decision_hour = pd.Series(df.index.hour == 14, index=df.index)

    out = pd.DataFrame(
        {
            "dia_w": diff_s * 0 + pd.Series(dia_w.reindex(day_key).to_numpy(), index=df.index),
            "noche_w": pd.Series(noche_w.reindex(day_key).to_numpy(), index=df.index),
            "diff_day": diff_s,
            "threshold": threshold_s,
            "atr_norm": pd.Series(atr_norm.reindex(day_key).to_numpy(), index=df.index),
            "is_decision_hour": is_decision_hour,
        },
        index=df.index,
    )
    return out


def generate_signals(df, w, margen_atr, hold):
    ind = indicators(df, w, margen_atr, hold)

    hours = df.index.hour
    is_decision = ind["is_decision_hour"]
    decision_ok = is_decision & (ind["diff_day"] >= ind["threshold"]) & ind["diff_day"].notna() & ind["threshold"].notna()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    decision_idx = np.where(decision_ok.to_numpy())[0]

    in_position = False
    exit_pos = -1

    entry_positions = []
    exit_positions = []

    for idx in decision_idx:
        if idx + 1 >= n:
            continue
        entry_pos = idx + 1
        # must be a valid, in-bounds, non-overlapping entry (single position at a time)
        if in_position and entry_pos <= exit_pos:
            continue
        exit_candidate = entry_pos + hold
        if exit_candidate >= n:
            continue
        entry_positions.append(entry_pos)
        exit_positions.append(exit_candidate)
        in_position = True
        exit_pos = exit_candidate

    for ep in entry_positions:
        entries[ep] = True
    for xp in exit_positions:
        exits[xp] = True

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)

    return entries_s, exits_s