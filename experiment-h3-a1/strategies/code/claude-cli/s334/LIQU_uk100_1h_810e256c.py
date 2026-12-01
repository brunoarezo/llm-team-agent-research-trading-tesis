import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_len": (7, 30, "int"),
    "k_drop": (1.5, 2.5, "float"),
    "trend_len": (150, 250, "int"),
    "range_pct": (80.0, 97.0, "float"),
    "hold_max": (4, 10, "int"),
}


def indicators(df, atr_len, k_drop, trend_len, range_pct, hold_max):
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
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()

    sma_trend = close.rolling(trend_len, min_periods=trend_len).mean()

    bar_range = high - low
    range_rank = bar_range.rolling(100, min_periods=100).apply(
        lambda x: (x[:-1] < x[-1]).sum() / (len(x) - 1) * 100.0
        if len(x) > 1
        else np.nan,
        raw=True,
    )

    drop_threshold = prev_close - k_drop * atr
    drop_size = prev_close - close

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["sma_trend"] = sma_trend
    out["bar_range"] = bar_range
    out["range_rank"] = range_rank
    out["drop_threshold"] = drop_threshold
    out["drop_size"] = drop_size
    return out


def generate_signals(df, atr_len, k_drop, trend_len, range_pct, hold_max):
    close = df["close"]
    ind = indicators(df, atr_len, k_drop, trend_len, range_pct, hold_max)

    capitulation = close < ind["drop_threshold"]
    uptrend = close > ind["sma_trend"]
    extreme_range = ind["range_rank"] > range_pct

    entries = capitulation & uptrend & extreme_range
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_high = np.full(n, np.nan)
    entry_bar_idx = np.full(n, -1, dtype=int)
    in_position = False
    bars_held = 0
    current_entry_high = np.nan

    close_vals = close.values
    high_vals = df["high"].values
    sma_vals = ind["sma_trend"].values
    entries_vals = entries.values

    for i in range(n):
        if in_position:
            bars_held += 1
            exit_now = False
            if high_vals[i] > current_entry_high:
                exit_now = True
            elif bars_held >= hold_max:
                exit_now = True
            elif not np.isnan(sma_vals[i]) and close_vals[i] < sma_vals[i]:
                exit_now = True

            if exit_now:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
                current_entry_high = np.nan

        if (not in_position) and entries_vals[i]:
            in_position = True
            bars_held = 0
            current_entry_high = high_vals[i]

    return entries, exits