import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "cierre_debil": (0.20, 0.50, "float"),
    "rango_max": (0.70, 1.30, "float"),
    "rango_n": (4, 20, "int"),
    "entry_offset": (0, 3, "int"),
    "hold_bars": (3, 15, "int"),
}


def _week_id(index):
    iso = index.isocalendar()
    return iso["year"].astype(int) * 100 + iso["week"].astype(int)


def indicators(df, cierre_debil, rango_max, rango_n, entry_offset, hold_bars):
    idx = df.index
    week_id = pd.Series(_week_id(idx), index=idx)

    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    true_range = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    n = len(df)
    week_change = week_id.ne(week_id.shift(1))
    week_change.iloc[0] = True
    week_group = week_change.cumsum()

    week_high = pd.Series(np.nan, index=idx)
    week_low = pd.Series(np.nan, index=idx)
    week_tr_sum = pd.Series(np.nan, index=idx)
    week_last_close = pd.Series(np.nan, index=idx)
    week_group_arr = week_group.values

    high_arr = high.values
    low_arr = low.values
    close_arr = close.values
    tr_arr = true_range.values

    cur_high = -np.inf
    cur_low = np.inf
    cur_tr_sum = 0.0
    cur_group = None

    week_high_vals = np.empty(n)
    week_low_vals = np.empty(n)
    week_tr_sum_vals = np.empty(n)
    week_last_close_vals = np.empty(n)

    for i in range(n):
        g = week_group_arr[i]
        if g != cur_group:
            cur_high = -np.inf
            cur_low = np.inf
            cur_tr_sum = 0.0
            cur_group = g
        cur_high = max(cur_high, high_arr[i])
        cur_low = min(cur_low, low_arr[i])
        if not math.isnan(tr_arr[i]):
            cur_tr_sum += tr_arr[i]
        week_high_vals[i] = cur_high
        week_low_vals[i] = cur_low
        week_tr_sum_vals[i] = cur_tr_sum
        week_last_close_vals[i] = close_arr[i]

    week_high[:] = week_high_vals
    week_low[:] = week_low_vals
    week_tr_sum[:] = week_tr_sum_vals
    week_last_close[:] = week_last_close_vals

    # Determine, for each bar, whether it is the last bar of its week
    # (i.e. the next bar belongs to a different week, or it's the final row).
    is_last_of_week = week_change.shift(-1).fillna(True).infer_objects(copy=False)
    is_last_of_week = week_id.ne(week_id.shift(-1))
    is_last_of_week.iloc[-1] = True

    # Build per-week summary using only bars up to and including the last bar
    # of each completed week, then shift the "closed week" info forward.
    closed_week_high = pd.Series(np.nan, index=idx)
    closed_week_low = pd.Series(np.nan, index=idx)
    closed_week_close = pd.Series(np.nan, index=idx)
    closed_week_range = pd.Series(np.nan, index=idx)

    mask_last = is_last_of_week.values
    ch = np.full(n, np.nan)
    cl = np.full(n, np.nan)
    cc = np.full(n, np.nan)
    cr = np.full(n, np.nan)
    for i in range(n):
        if mask_last[i]:
            ch[i] = week_high_vals[i]
            cl[i] = week_low_vals[i]
            cc[i] = week_last_close_vals[i]
            cr[i] = week_tr_sum_vals[i]

    closed_week_high[:] = ch
    closed_week_low[:] = cl
    closed_week_close[:] = cc
    closed_week_range[:] = cr

    # forward-fill only from *past* completed weeks: shift by 1 so the info
    # is only available starting the bar AFTER the week actually closed.
    closed_week_high_ffill = closed_week_high.shift(1).ffill()
    closed_week_low_ffill = closed_week_low.shift(1).ffill()
    closed_week_close_ffill = closed_week_close.shift(1).ffill()
    closed_week_range_ffill = closed_week_range.shift(1).ffill()

    week_range_span = closed_week_high_ffill - closed_week_low_ffill
    cierre_rel = (closed_week_close_ffill - closed_week_low_ffill) / week_range_span.replace(0, np.nan)

    # Average true range of the last rango_n completed weeks (excluding current
    # incomplete week), computed from the series of one-value-per-completed-week
    # true-range sums.
    week_range_series_only_last = closed_week_range.copy()
    # forward index of completed weeks with their TR sum, aligned at the bar they closed
    week_tr_at_close = closed_week_range.dropna()
    avg_week_tr_at_close = week_tr_at_close.rolling(window=rango_n, min_periods=rango_n).mean()
    avg_week_tr_full = pd.Series(np.nan, index=idx)
    avg_week_tr_full.loc[avg_week_tr_at_close.index] = avg_week_tr_at_close.values
    avg_week_tr_full_ffill = avg_week_tr_full.shift(1).ffill()

    range_ratio = closed_week_range_ffill / avg_week_tr_full_ffill.replace(0, np.nan)

    # Bar index within the new week (0 for the first bar of a new week)
    bar_in_week = pd.Series(0, index=idx, dtype=int)
    biw = np.zeros(n, dtype=int)
    counter = 0
    prev_group = None
    for i in range(n):
        g = week_group_arr[i]
        if g != prev_group:
            counter = 0
            prev_group = g
        else:
            counter += 1
        biw[i] = counter
    bar_in_week[:] = biw

    out = pd.DataFrame(index=idx)
    out["cierre_rel_semana_previa"] = cierre_rel
    out["range_ratio_semana_previa"] = range_ratio
    out["closed_week_high_prev"] = closed_week_high_ffill
    out["bar_in_week"] = bar_in_week
    out["true_range"] = true_range
    return out


def generate_signals(df, cierre_debil, rango_max, rango_n, entry_offset, hold_bars):
    ind = indicators(df, cierre_debil, rango_max, rango_n, entry_offset, hold_bars)

    cierre_rel = ind["cierre_rel_semana_previa"]
    range_ratio = ind["range_ratio_semana_previa"]
    closed_week_high_prev = ind["closed_week_high_prev"]
    bar_in_week = ind["bar_in_week"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    valid_setup = (
        cierre_rel.notna()
        & range_ratio.notna()
        & (cierre_rel <= cierre_debil)
        & (range_ratio <= rango_max)
        & (bar_in_week == entry_offset)
    )

    entries[:] = valid_setup.values

    close = df["close"].values
    high = df["high"].values
    target_arr = closed_week_high_prev.values

    entry_indices = np.where(valid_setup.values)[0]

    for idx_pos in entry_indices:
        target = target_arr[idx_pos]
        exit_idx = min(idx_pos + hold_bars, n - 1)
        found_target = False
        if not math.isnan(target):
            for j in range(idx_pos + 1, exit_idx + 1):
                if high[j] > target:
                    exits.iloc[j] = True
                    found_target = True
                    break
        if not found_target:
            exits.iloc[exit_idx] = True

    return entries, exits