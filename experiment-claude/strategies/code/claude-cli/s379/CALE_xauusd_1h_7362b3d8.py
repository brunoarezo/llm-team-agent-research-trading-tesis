import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_bars": (6, 24, "int"),
    "calm_mult": (0.6, 1.4, "float"),
    "hold_bars": (6, 48, "int"),
    "stop_atr": (0.5, 4.0, "float"),
    "entry_hour": (12, 23, "int"),
}


def indicators(df, n_bars, calm_mult, hold_bars, stop_atr, entry_hour):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr_n = tr.rolling(window=n_bars, min_periods=n_bars).mean()

    true_range_n = high.rolling(window=n_bars, min_periods=n_bars).max() - low.rolling(
        window=n_bars, min_periods=n_bars
    ).min()

    median_range_200 = true_range_n.rolling(window=200, min_periods=200).median()

    calm_threshold = median_range_200 * calm_mult

    is_calm = true_range_n < calm_threshold

    is_friday = df.index.dayofweek == 4
    at_entry_hour = df.index.hour == entry_hour

    out = pd.DataFrame(index=df.index)
    out["true_range_n"] = true_range_n
    out["median_range_200"] = median_range_200
    out["calm_threshold"] = calm_threshold
    out["atr_n"] = atr_n
    out["is_calm"] = is_calm
    out["is_friday_entry_window"] = is_friday & at_entry_hour

    return out


def generate_signals(df, n_bars, calm_mult, hold_bars, stop_atr, entry_hour):
    ind = indicators(df, n_bars, calm_mult, hold_bars, stop_atr, entry_hour)

    entries = (ind["is_friday_entry_window"] & ind["is_calm"]).fillna(False)

    close = df["close"]
    low = df["low"]
    atr_n = ind["atr_n"]

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx_positions = np.flatnonzero(entries.to_numpy())

    for pos in entry_idx_positions:
        entry_price = close.iloc[pos]
        entry_atr = atr_n.iloc[pos]

        if pd.isna(entry_atr):
            continue

        stop_price = entry_price - stop_atr * entry_atr

        exit_pos = min(pos + hold_bars, n - 1)

        stop_hit_pos = None
        end_scan = min(pos + hold_bars, n - 1)
        for j in range(pos + 1, end_scan + 1):
            if low.iloc[j] < stop_price:
                stop_hit_pos = j
                break

        final_pos = stop_hit_pos if stop_hit_pos is not None else exit_pos
        exits.iloc[final_pos] = True

    return entries, exits