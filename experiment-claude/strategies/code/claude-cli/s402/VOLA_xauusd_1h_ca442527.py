import pandas as pd
import numpy as np

PARAM_SPACE = {
    "rank_len": (100, 1500, "int"),
    "rank_q": (0.80, 0.97, "float"),
    "close_pos": (0.3, 0.7, "float"),
    "hold_bars": (3, 20, "int"),
}


def indicators(df, rank_len, rank_q, close_pos, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    true_range = (high - low).astype(float)

    rank_quantile = true_range.rolling(rank_len, min_periods=rank_len).quantile(rank_q)
    median_quantile = true_range.rolling(rank_len, min_periods=rank_len).quantile(0.5)

    denom = (high - low).replace(0.0, np.nan)
    close_position = (close - low) / denom

    bar_return = close - open_

    out = pd.DataFrame(index=df.index)
    out["true_range"] = true_range
    out["rank_quantile"] = rank_quantile
    out["median_quantile"] = median_quantile
    out["close_position"] = close_position
    out["bar_return"] = bar_return
    return out


def generate_signals(df, rank_len, rank_q, close_pos, hold_bars):
    ind = indicators(df, rank_len, rank_q, close_pos, hold_bars)

    expanded_range = ind["true_range"] > ind["rank_quantile"]
    negative_bar = ind["bar_return"] < 0
    recovered_close = ind["close_position"] > close_pos

    raw_entry = expanded_range & negative_bar & recovered_close
    raw_entry = raw_entry.fillna(False)

    entries = raw_entry.shift(1)
    entries = entries.fillna(False).astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    vol_normalized = (ind["true_range"] < ind["median_quantile"]).fillna(False)

    entry_idx = np.flatnonzero(entries.to_numpy())
    idx_positions = np.arange(n)

    for i in entry_idx:
        time_exit = i + hold_bars
        search_end = min(time_exit, n - 1)
        exit_pos = time_exit if time_exit < n else (n - 1)

        if i + 1 <= search_end:
            window_vals = vol_normalized.iloc[i + 1: search_end + 1]
            true_positions = idx_positions[i + 1: search_end + 1][window_vals.to_numpy()]
            if len(true_positions) > 0:
                exit_pos = true_positions[0]

        if exit_pos < n:
            exits.iloc[exit_pos] = True

    return entries, exits