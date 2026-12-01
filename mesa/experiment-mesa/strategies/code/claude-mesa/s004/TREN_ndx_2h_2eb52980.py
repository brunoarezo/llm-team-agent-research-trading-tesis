import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "trend_win": (60, 220, "int"),
    "pull_atr": (1.0, 2.8, "float"),
    "tgt_frac": (0.5, 1.2, "float"),
    "hold_max": (20, 64, "int"),
}


def indicators(df, trend_win, pull_atr, tgt_frac, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr20 = tr.rolling(20, min_periods=20).mean()

    sma_trend = close.rolling(trend_win, min_periods=trend_win).mean()

    h60 = close.rolling(60, min_periods=60).max()

    pullback_depth = h60 - low
    pullback_thr = pull_atr * atr20

    bullish_close = (close > open_) & (close > prev_close)
    breaks_prev_high = close > high.shift(1)

    out = pd.DataFrame(index=df.index)
    out["atr20"] = atr20
    out["sma_trend"] = sma_trend
    out["h60"] = h60
    out["pullback_depth"] = pullback_depth
    out["pullback_thr"] = pullback_thr
    out["bullish_close"] = bullish_close.astype(float)
    out["breaks_prev_high"] = breaks_prev_high.astype(float)
    out["uptrend"] = (close > sma_trend).astype(float)
    out["pullback_deep_enough"] = (pullback_depth >= pullback_thr).astype(float)
    return out


def generate_signals(df, trend_win, pull_atr, tgt_frac, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]

    ind = indicators(df, trend_win, pull_atr, tgt_frac, hold_max)
    atr20 = ind["atr20"]
    sma_trend = ind["sma_trend"]
    h60 = ind["h60"]

    prev_close = close.shift(1)
    prev_high = high.shift(1)

    is_uptrend = close > sma_trend
    deep_pullback = (h60 - low) >= (pull_atr * atr20)
    turn_up_close = (close > prev_high) & (close > open_) & (close > prev_close)

    try:
        hour = df.index.hour
        not_midnight = pd.Series(hour != 0, index=df.index)
    except AttributeError:
        not_midnight = pd.Series(True, index=df.index)

    raw_entry = is_uptrend & deep_pullback & turn_up_close & not_midnight
    raw_entry = raw_entry.fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.values
    low_vals = low.values
    atr_vals = atr20.values
    h60_vals = h60.values
    raw_entry_vals = raw_entry.values

    try:
        hour_vals = df.index.hour.values
    except AttributeError:
        hour_vals = np.full(n, -1)

    in_position = False
    entry_idx = -1
    E = Lo = A = P = np.nan

    for t in range(n):
        if in_position:
            bars_held = t - entry_idx
            target_hit = close_vals[t] >= (E + tgt_frac * P)
            invalid_hit = close_vals[t] <= (Lo - 0.5 * A)
            time_hit = bars_held >= hold_max

            should_close = target_hit or invalid_hit or time_hit

            if should_close:
                if hour_vals[t] == 0 and t < n - 1:
                    # defer close to next bar
                    pass
                else:
                    exits[t] = True
                    in_position = False
                    entry_idx = -1
            continue

        if raw_entry_vals[t]:
            if not (np.isnan(atr_vals[t]) or np.isnan(h60_vals[t])):
                entries[t] = True
                in_position = True
                entry_idx = t
                E = close_vals[t]
                Lo = low_vals[t]
                A = atr_vals[t]
                P = h60_vals[t] - Lo

    # handle deferred closes at 00:00: scan forward for pending closes that
    # were skipped due to midnight bar
    in_position = False
    entry_idx = -1
    E = Lo = A = P = np.nan
    entries2 = np.zeros(n, dtype=bool)
    exits2 = np.zeros(n, dtype=bool)
    pending_close = False

    for t in range(n):
        if in_position:
            bars_held = t - entry_idx
            target_hit = close_vals[t] >= (E + tgt_frac * P)
            invalid_hit = close_vals[t] <= (Lo - 0.5 * A)
            time_hit = bars_held >= hold_max
            should_close = target_hit or invalid_hit or time_hit or pending_close

            if should_close:
                if hour_vals[t] == 0:
                    pending_close = True
                else:
                    exits2[t] = True
                    in_position = False
                    entry_idx = -1
                    pending_close = False
            continue

        if raw_entry_vals[t]:
            if not (np.isnan(atr_vals[t]) or np.isnan(h60_vals[t])):
                entries2[t] = True
                in_position = True
                entry_idx = t
                E = close_vals[t]
                Lo = low_vals[t]
                A = atr_vals[t]
                P = h60_vals[t] - Lo

    entries_series = pd.Series(entries2, index=df.index)
    exits_series = pd.Series(exits2, index=df.index)
    return entries_series, exits_series