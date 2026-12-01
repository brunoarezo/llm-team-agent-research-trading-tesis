import pandas as pd
import numpy as np

PARAM_SPACE = {
    "compression_bars": (4, 16, "int"),
    "compression_threshold": (0.4, 0.9, "float"),
    "lookback_days": (10, 40, "int"),
    "entry_window_bars": (3, 12, "int"),
    "target_multiple": (1.0, 3.0, "float"),
}

LONDON_OPEN_HOUR = 8
NY_CLOSE_HOUR = 21


def _session_frame(df, compression_bars, lookback_days):
    idx = df.index
    hour = idx.hour
    minute = idx.minute
    is_open_bar = pd.Series((hour == LONDON_OPEN_HOUR) & (minute == 0), index=idx)
    is_close_bar = pd.Series((hour == NY_CLOSE_HOUR) & (minute == 0), index=idx)

    high = df["high"]
    low = df["low"]

    range_high_raw = high.shift(1).rolling(compression_bars, min_periods=compression_bars).max()
    range_low_raw = low.shift(1).rolling(compression_bars, min_periods=compression_bars).min()
    range_amp_raw = range_high_raw - range_low_raw

    range_high = range_high_raw.where(is_open_bar).ffill()
    range_low = range_low_raw.where(is_open_bar).ffill()
    range_amp = range_amp_raw.where(is_open_bar).ffill()

    open_bar_amp = range_amp_raw.where(is_open_bar).dropna()
    daily_avg = open_bar_amp.rolling(lookback_days, min_periods=lookback_days).mean().shift(1)
    avg_amp = daily_avg.reindex(idx).ffill()

    session_id = is_open_bar.cumsum()
    bars_since_open = df.groupby(session_id).cumcount().astype(float)
    bars_since_open[session_id == 0] = np.nan

    return range_high, range_low, range_amp, avg_amp, bars_since_open, is_close_bar


def indicators(df, compression_bars, compression_threshold, lookback_days, entry_window_bars, target_multiple):
    range_high, range_low, range_amp, avg_amp, bars_since_open, is_close_bar = _session_frame(
        df, compression_bars, lookback_days
    )

    compression_ratio = range_amp / avg_amp.replace(0.0, np.nan)
    target_level = range_high + target_multiple * range_amp
    stop_level = range_low

    out = pd.DataFrame(index=df.index)
    out["range_high"] = range_high
    out["range_low"] = range_low
    out["range_amplitude"] = range_amp
    out["avg_amplitude"] = avg_amp
    out["compression_ratio"] = compression_ratio
    out["target_level"] = target_level
    out["stop_level"] = stop_level
    out["bars_since_open"] = bars_since_open
    return out


def generate_signals(df, compression_bars, compression_threshold, lookback_days, entry_window_bars, target_multiple):
    range_high, range_low, range_amp, avg_amp, bars_since_open, is_close_bar = _session_frame(
        df, compression_bars, lookback_days
    )

    target_level = range_high + target_multiple * range_amp
    stop_level = range_low

    in_entry_window = (bars_since_open >= 0) & (bars_since_open < entry_window_bars)
    compressed = range_amp < (compression_threshold * avg_amp)
    breakout = df["close"] > range_high

    entries = (in_entry_window & compressed & breakout).fillna(False).astype(bool)

    stop_hit = df["low"] <= stop_level
    target_hit = df["high"] >= target_level
    time_exit = is_close_bar

    exits = (stop_hit.fillna(False) | target_hit.fillna(False) | time_exit.fillna(False)).astype(bool)

    return entries, exits