import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_hist": (20, 60, "int"),
    "k_std": (0.6, 2.2, "float"),
    "h_bars": (2, 8, "int"),
    "range_lookback": (20, 60, "int"),
}


def _fixing_window_stats(df, n_hist, range_lookback):
    idx = df.index
    hours = idx.hour
    minutes = idx.minute

    is_start = (hours == 15) & (minutes == 0)
    is_end = (hours == 15) & (minutes == 30)

    open_start = df["open"].where(is_start)
    close_end = df["close"].where(is_end)

    open_start_ff = open_start.ffill()
    close_end_ff = close_end.ffill()

    ret_fix_raw = (close_end_ff / open_start_ff) - 1.0
    ret_fix = ret_fix_raw.where(is_end)

    high_end = df["high"].where(is_end)
    low_end = df["low"].where(is_end)
    true_range_raw = (high_end - low_end).where(is_end)

    ret_fix_daily = ret_fix.dropna()
    ret_fix_shifted = ret_fix_daily.shift(1)
    std_fix_daily = ret_fix_shifted.rolling(n_hist, min_periods=n_hist).std()

    tr_daily = true_range_raw.dropna()
    tr_shifted = tr_daily.shift(1)
    tr_median_daily = tr_shifted.rolling(range_lookback, min_periods=range_lookback).median()

    std_fix_full = std_fix_daily.reindex(idx)
    tr_median_full = tr_median_daily.reindex(idx)
    tr_full = true_range_raw.reindex(idx)
    ret_fix_full = ret_fix.reindex(idx)
    open_fix_full = open_start.reindex(idx)

    std_fix_ff = std_fix_full.ffill()
    tr_median_ff = tr_median_full.ffill()
    tr_ff = tr_full.ffill()
    ret_fix_ff = ret_fix_full.ffill()
    open_fix_ff = open_fix_full.ffill()

    is_after_fix_close = (hours > 15) | ((hours == 15) & (minutes >= 30))

    return {
        "ret_fix": ret_fix_ff.where(is_after_fix_close),
        "std_fix": std_fix_ff.where(is_after_fix_close),
        "true_range": tr_ff.where(is_after_fix_close),
        "tr_median": tr_median_ff.where(is_after_fix_close),
        "fix_open": open_fix_ff.where(is_after_fix_close),
        "is_end_bar": is_end,
    }


def indicators(df, n_hist, k_std, h_bars, range_lookback):
    stats = _fixing_window_stats(df, n_hist, range_lookback)

    ret_fix = stats["ret_fix"]
    std_fix = stats["std_fix"]
    true_range = stats["true_range"]
    tr_median = stats["tr_median"]
    fix_open = stats["fix_open"]

    threshold = -k_std * std_fix
    anomalous_move = ret_fix < threshold
    range_confirmed = true_range > tr_median

    out = pd.DataFrame(index=df.index)
    out["ret_fix"] = ret_fix
    out["std_fix"] = std_fix
    out["threshold"] = threshold
    out["true_range"] = true_range
    out["tr_median"] = tr_median
    out["fix_open"] = fix_open
    out["anomalous_move"] = anomalous_move.astype(float)
    out["range_confirmed"] = range_confirmed.astype(float)

    return out


def generate_signals(df, n_hist, k_std, h_bars, range_lookback):
    ind = indicators(df, n_hist, k_std, h_bars, range_lookback)
    idx = df.index

    hours = idx.hour
    minutes = idx.minute
    is_entry_bar = (hours == 16) & (minutes == 0)

    valid = ind["ret_fix"].notna() & ind["std_fix"].notna() & ind["tr_median"].notna()

    entry_condition = (
        is_entry_bar
        & valid
        & (ind["anomalous_move"] > 0.5)
        & (ind["range_confirmed"] > 0.5)
    )

    entries = entry_condition.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=idx)

    fix_open_arr = ind["fix_open"].to_numpy()
    close_arr = df["close"].to_numpy()
    entries_arr = entries.to_numpy()

    entry_positions = np.flatnonzero(entries_arr)

    for pos in entry_positions:
        target_open = fix_open_arr[pos]
        time_exit_pos = pos + h_bars
        if time_exit_pos >= n:
            time_exit_pos = n - 1

        exit_pos = time_exit_pos
        if not np.isnan(target_open):
            for j in range(pos + 1, time_exit_pos + 1):
                if close_arr[j] >= target_open:
                    exit_pos = j
                    break

        exits.iloc[exit_pos] = True

    return entries, exits