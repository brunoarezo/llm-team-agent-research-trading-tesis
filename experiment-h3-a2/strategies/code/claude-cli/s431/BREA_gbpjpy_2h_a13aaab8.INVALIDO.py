import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "range_hours": (2, 16, "int"),
    "buffer_atr": (0.0, 1.0, "float"),
    "max_range_q": (0.2, 1.0, "float"),
    "hold_bars": (1, 12, "int"),
    "stop_atr": (0.5, 4.0, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def _atr(df, n=20):
    tr = _true_range(df)
    return tr.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()


def _night_range(df, range_hours):
    # Determine bar duration in hours from the index to convert range_hours to bar count.
    idx = df.index
    if len(idx) > 1:
        diffs = idx.to_series().diff().dropna()
        median_delta = diffs.median()
        bar_hours = median_delta.total_seconds() / 3600.0
        if bar_hours <= 0 or np.isnan(bar_hours):
            bar_hours = 2.0
    else:
        bar_hours = 2.0

    n_bars = max(1, int(round(range_hours / bar_hours)))

    # Rolling max/min over the past n_bars, using only fully closed bars BEFORE
    # the current bar (shifted by 1 to avoid using the current bar's own high/low).
    night_high = df["high"].shift(1).rolling(window=n_bars, min_periods=n_bars).max()
    night_low = df["low"].shift(1).rolling(window=n_bars, min_periods=n_bars).min()
    night_amp = night_high - night_low
    return night_high, night_low, night_amp, n_bars


def indicators(df, range_hours, buffer_atr, max_range_q, hold_bars, stop_atr):
    atr = _atr(df, 20)
    night_high, night_low, night_amp, n_bars = _night_range(df, range_hours)

    # Rolling quantile of amplitude over the last 60 days worth of bars.
    idx = df.index
    if len(idx) > 1:
        diffs = idx.to_series().diff().dropna()
        median_delta = diffs.median()
        bar_hours = median_delta.total_seconds() / 3600.0
        if bar_hours <= 0 or np.isnan(bar_hours):
            bar_hours = 2.0
    else:
        bar_hours = 2.0
    bars_per_60d = max(10, int(round((60 * 24) / bar_hours)))

    # Only use past amplitudes (shifted) to compute the quantile threshold,
    # never including the current bar's own night_amp in its own quantile window.
    amp_hist = night_amp.shift(1)
    amp_quantile_thresh = amp_hist.rolling(
        window=bars_per_60d, min_periods=max(5, n_bars * 3)
    ).quantile(max_range_q)

    is_compressed = night_amp <= amp_quantile_thresh

    breakout_level = night_high + buffer_atr * atr

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["night_high"] = night_high
    out["night_low"] = night_low
    out["night_amp"] = night_amp
    out["amp_quantile_thresh"] = amp_quantile_thresh
    out["is_compressed"] = is_compressed.astype(float)
    out["breakout_level"] = breakout_level
    return out


def generate_signals(df, range_hours, buffer_atr, max_range_q, hold_bars, stop_atr):
    ind = indicators(df, range_hours, buffer_atr, max_range_q, hold_bars, stop_atr)

    close = df["close"]
    night_high = ind["night_high"]
    breakout_level = ind["breakout_level"]
    is_compressed = ind["is_compressed"] == 1.0
    atr = ind["atr"]

    valid = night_high.notna() & breakout_level.notna() & atr.notna()

    raw_entry = (close > breakout_level) & is_compressed & valid

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    stop_price = np.nan
    n = len(df)

    close_vals = close.values
    night_high_vals = night_high.values
    atr_vals = atr.values
    raw_entry_vals = raw_entry.values

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_price = close_vals[i]
                stop_price = entry_price - stop_atr * atr_vals[i]
        else:
            bars_held = i - entry_idx
            failed_breakout = (not np.isnan(night_high_vals[i])) and (
                close_vals[i] < night_high_vals[i]
            )
            stop_hit = (not np.isnan(stop_price)) and (close_vals[i] < stop_price)
            time_exit = bars_held >= hold_bars

            if failed_breakout or stop_hit or time_exit:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                stop_price = np.nan

    return entries, exits