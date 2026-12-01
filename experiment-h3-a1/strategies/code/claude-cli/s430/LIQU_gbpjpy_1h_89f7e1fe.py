import pandas as pd
import numpy as np

PARAM_SPACE = {
    "range_len": (6, 60, "int"),
    "lookback": (150, 1500, "int"),
    "range_pct": (0.70, 0.98, "float"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, range_len, lookback, range_pct, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    bar_range = high - low

    prior_low_min = low.shift(1).rolling(window=range_len, min_periods=range_len).min()
    sweep = (low < prior_low_min).astype(float)

    range_rank = bar_range.rolling(window=lookback, min_periods=lookback).quantile(range_pct)
    range_high_vol = (bar_range >= range_rank).astype(float)

    denom = (high - low).replace(0, np.nan)
    close_pos = (close - low) / denom
    close_pos = close_pos.fillna(0.5)
    lower_third = (close_pos <= (1.0 / 3.0)).astype(float)

    vol_median = volume.rolling(window=lookback, min_periods=lookback).median()
    high_volume = (volume > vol_median).astype(float)

    sweep_bar = ((sweep > 0) & (range_high_vol > 0) & (lower_third > 0) & (high_volume > 0)).astype(float)

    prior_close = close.shift(1)

    out = pd.DataFrame(index=df.index)
    out["bar_range"] = bar_range
    out["prior_low_min"] = prior_low_min
    out["range_quantile"] = range_rank
    out["close_pos"] = close_pos
    out["vol_median"] = vol_median
    out["sweep_bar"] = sweep_bar
    out["prior_close_at_sweep"] = prior_close
    return out


def generate_signals(df, range_len, lookback, range_pct, hold_bars):
    ind = indicators(df, range_len, lookback, range_pct, hold_bars)
    close = df["close"]

    sweep_bar = ind["sweep_bar"] > 0
    entries = sweep_bar.shift(1).fillna(False).astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.where(entries.to_numpy())[0]
    target_level = ind["prior_close_at_sweep"].shift(1)

    close_vals = close.to_numpy()
    target_vals = target_level.to_numpy()

    for idx in entry_idx:
        level = target_vals[idx]
        if np.isnan(level):
            exit_pos = min(idx + hold_bars, n - 1)
            exits.iloc[exit_pos] = True
            continue

        exit_pos = None
        max_j = min(idx + hold_bars, n - 1)
        for j in range(idx + 1, max_j + 1):
            if close_vals[j] > level:
                exit_pos = j
                break
        if exit_pos is None:
            exit_pos = max_j
        exits.iloc[exit_pos] = True

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits