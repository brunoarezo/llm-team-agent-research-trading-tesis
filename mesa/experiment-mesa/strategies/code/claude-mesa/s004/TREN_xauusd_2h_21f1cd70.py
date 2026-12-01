import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_win": (120, 600, "int"),
    "contain_frac": (0.15, 0.55, "float"),
    "exp_mult": (3.0, 9.0, "float"),
    "hold_max": (100, 600, "int"),
}


def indicators(df, trend_win, contain_frac, exp_mult, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    sma_trend = close.rolling(window=trend_win, min_periods=trend_win).mean()
    rng = high - low
    prev_high = high.shift(1)
    prev_low = low.shift(1)
    prev_rng = rng.shift(1)

    true_range = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr50 = true_range.rolling(window=50, min_periods=50).mean()

    contained = (high <= prev_high) & (low >= prev_low) & (rng <= contain_frac * prev_rng)
    in_trend = close > sma_trend
    not_midnight = df.index.to_series(index=df.index).apply(lambda t: t.hour) != 0

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["rng"] = rng
    out["true_range"] = true_range
    out["atr50"] = atr50
    out["contained"] = contained.astype(float)
    out["in_trend"] = in_trend.astype(float)
    out["not_midnight"] = not_midnight.astype(float)
    return out


def generate_signals(df, trend_win, contain_frac, exp_mult, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    sma_trend = close.rolling(window=trend_win, min_periods=trend_win).mean()
    rng = high - low
    prev_high = high.shift(1)
    prev_low = low.shift(1)
    prev_rng = rng.shift(1)

    true_range = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr50 = true_range.rolling(window=50, min_periods=50).mean()

    hours = np.array([t.hour for t in df.index])

    candidate_entry = (
        (hours != 0)
        & (close > sma_trend)
        & (high <= prev_high)
        & (low >= prev_low)
        & (rng <= contain_frac * prev_rng)
    )
    candidate_entry = candidate_entry.fillna(False).to_numpy()

    close_arr = close.to_numpy()
    high_arr = high.to_numpy()
    low_arr = low.to_numpy()
    atr50_arr = atr50.to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    stop_level = np.nan
    atr_frozen = np.nan
    entry_price = np.nan

    for i in range(n):
        if not in_position:
            if candidate_entry[i] and not np.isnan(atr50_arr[i]):
                entries[i] = True
                in_position = True
                entry_idx = i
                entry_price = close_arr[i]
                stop_level = low_arr[i]
                atr_frozen = atr50_arr[i]
        else:
            bars_held = i - entry_idx
            cond_a = close_arr[i] < stop_level
            cond_b = (high_arr[i] - low_arr[i]) > exp_mult * atr_frozen and close_arr[i] > entry_price
            cond_c = bars_held >= hold_max
            if cond_a or cond_b or cond_c:
                exits[i] = True
                in_position = False
                entry_idx = -1
                stop_level = np.nan
                atr_frozen = np.nan
                entry_price = np.nan

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits