import pandas as pd
import numpy as np

PARAM_SPACE = {
    "squeeze_pct": (15.0, 60.0, "float"),
    "breakout_lookback": (10, 60, "int"),
    "vol_mult": (1.0, 2.5, "float"),
    "stop_atr": (1.0, 4.0, "float"),
    "max_hold": (6, 60, "int"),
}


def indicators(df, squeeze_pct, breakout_lookback, vol_mult, stop_atr, max_hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    atr = tr.ewm(alpha=1.0 / 14, min_periods=14, adjust=False).mean()
    atr_pct = atr / close

    # Rolling percentile rank of current atr_pct within its last 300 bars
    # (using only past and current data, expanding-safe via rolling window).
    def _pct_rank(window):
        if len(window) < 30:
            return np.nan
        arr = window.values
        current = arr[-1]
        return 100.0 * (arr <= current).sum() / len(arr)

    squeeze_rank = atr_pct.rolling(window=300, min_periods=30).apply(_pct_rank, raw=False)

    # Breakout level: highest close of the breakout_lookback bars STRICTLY
    # before the current bar (shift(1) ensures no lookahead / self-inclusion).
    breakout_level = close.shift(1).rolling(window=breakout_lookback, min_periods=breakout_lookback).max()

    vol_median = volume.rolling(window=100, min_periods=20).median()
    vol_ratio = volume / vol_median

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_pct"] = atr_pct
    out["squeeze_rank"] = squeeze_rank
    out["breakout_level"] = breakout_level
    out["vol_median"] = vol_median
    out["vol_ratio"] = vol_ratio
    return out


def generate_signals(df, squeeze_pct, breakout_lookback, vol_mult, stop_atr, max_hold):
    ind = indicators(df, squeeze_pct, breakout_lookback, vol_mult, stop_atr, max_hold)
    close = df["close"]

    was_squeezed = ind["squeeze_rank"] <= squeeze_pct
    breaks_out = close > ind["breakout_level"]
    vol_confirmed = ind["vol_ratio"] > vol_mult

    entries = (was_squeezed & breaks_out & vol_confirmed).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    peak_price = -np.inf
    atr_vals = ind["atr"].values
    close_vals = close.values

    for i in range(n):
        if in_position:
            if close_vals[i] > peak_price:
                peak_price = close_vals[i]

            bars_held = i - entry_idx
            atr_at_entry_window = atr_vals[i]
            stop_triggered = False
            if not np.isnan(atr_at_entry_window):
                drawdown = peak_price - close_vals[i]
                if drawdown >= stop_atr * atr_at_entry_window:
                    stop_triggered = True

            time_triggered = bars_held >= max_hold

            if stop_triggered or time_triggered:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                peak_price = -np.inf
            elif entries.iloc[i]:
                # already in position, ignore new entry signal
                pass
        else:
            if entries.iloc[i]:
                in_position = True
                entry_idx = i
                peak_price = close_vals[i]

    # Prevent overlapping entries: only keep entries that actually open
    # a new position (i.e., when not already in a position at that bar).
    filtered_entries = pd.Series(False, index=df.index)
    in_position = False
    entry_idx = -1
    peak_price = -np.inf
    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            atr_now = atr_vals[i]
            if close_vals[i] > peak_price:
                peak_price = close_vals[i]
            stop_triggered = (not np.isnan(atr_now)) and (peak_price - close_vals[i] >= stop_atr * atr_now)
            time_triggered = bars_held >= max_hold
            if stop_triggered or time_triggered:
                in_position = False
                entry_idx = -1
                peak_price = -np.inf
        else:
            if entries.iloc[i]:
                filtered_entries.iloc[i] = True
                in_position = True
                entry_idx = i
                peak_price = close_vals[i]

    return filtered_entries, exits