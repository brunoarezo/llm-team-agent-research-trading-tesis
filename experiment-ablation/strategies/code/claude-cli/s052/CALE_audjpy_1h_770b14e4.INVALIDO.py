import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_len": (5, 30, "int"),
    "range_max": (0.2, 1.8, "float"),
    "target_mult": (0.3, 2.7, "float"),
}


def _asian_range(df):
    date_key = df.index.normalize()
    hour = df.index.hour
    asian_mask = hour <= 5

    high_masked = df["high"].where(asian_mask)
    low_masked = df["low"].where(asian_mask)

    asian_high_running = high_masked.groupby(date_key).cummax()
    asian_low_running = low_masked.groupby(date_key).cummin()

    asian_high = asian_high_running.groupby(date_key).ffill()
    asian_low = asian_low_running.groupby(date_key).ffill()

    return asian_high, asian_low, date_key, hour


def _daily_atr(df, atr_len, date_key):
    daily = df.resample("1D").agg({"high": "max", "low": "min", "close": "last"})
    prev_close = daily["close"].shift(1)
    tr = pd.concat(
        [
            daily["high"] - daily["low"],
            (daily["high"] - prev_close).abs(),
            (daily["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr_daily = tr.rolling(atr_len, min_periods=atr_len).mean()
    atr_daily_known = atr_daily.shift(1)

    atr_hourly = atr_daily_known.reindex(date_key)
    atr_hourly.index = date_key.index if hasattr(date_key, "index") else atr_hourly.index
    atr_hourly = pd.Series(atr_hourly.values, index=date_key.index) if hasattr(date_key, "index") else atr_hourly
    return atr_hourly


def indicators(df, atr_len, range_max, target_mult):
    asian_high, asian_low, date_key, hour = _asian_range(df)
    amplitude = asian_high - asian_low
    atr_daily = _daily_atr(df, atr_len, date_key)
    target_level = asian_high + target_mult * amplitude

    out = pd.DataFrame(index=df.index)
    out["asian_high"] = asian_high
    out["asian_low"] = asian_low
    out["asian_amplitude"] = amplitude
    out["atr_daily"] = atr_daily
    out["target_level"] = target_level
    out["compression_ratio"] = amplitude / (range_max * atr_daily)
    return out


def generate_signals(df, atr_len, range_max, target_mult):
    asian_high, asian_low, date_key, hour = _asian_range(df)
    amplitude = asian_high - asian_low
    atr_daily = _daily_atr(df, atr_len, date_key)

    close = df["close"]
    prev_close = close.shift(1)
    prev_asian_high = asian_high.shift(1)

    entry_window = (hour >= 7) & (hour <= 9)
    compressed = amplitude < (range_max * atr_daily)

    breakout_now = close > asian_high
    breakout_prev = prev_close <= prev_asian_high

    entries = entry_window & breakout_now & breakout_prev & compressed
    entries = entries.fillna(False)

    target_level = asian_high + target_mult * amplitude
    exit_hour = hour == 16
    exit_stop = df["low"] < asian_low
    exit_target = df["high"] >= target_level

    exits = exit_hour | exit_stop | exit_target
    exits = exits.fillna(False)

    return entries, exits