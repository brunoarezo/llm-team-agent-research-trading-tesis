import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_window_start_hour": (8, 15, "int"),
    "entry_window_end_hour": (16, 22, "int"),
    "exit_hour": (18, 23, "int"),
    "vol_mult": (1.0, 3.0, "float"),
    "median_window": (10, 40, "int"),
}


def _prev_day_high(df, dates):
    daily_high_by_date = df.groupby(dates)["high"].max()
    prev_daily_high = daily_high_by_date.shift(1)
    date_key = pd.Series(dates, index=df.index)
    return date_key.map(prev_daily_high)


def _vol_median_by_hour(df, dates, times, median_window):
    pivot = df.pivot_table(index=dates, columns=times, values="volume", aggfunc="mean")
    min_periods = max(3, median_window // 4)
    rolling_med = pivot.rolling(window=median_window, min_periods=min_periods).median().shift(1)
    med_stacked = rolling_med.stack()
    med_stacked.index.names = ["date", "time"]
    lookup = pd.MultiIndex.from_arrays([dates, times], names=["date", "time"])
    values = med_stacked.reindex(lookup).values
    return pd.Series(values, index=df.index)


def indicators(df, entry_window_start_hour, entry_window_end_hour, exit_hour, vol_mult, median_window):
    idx = df.index
    dates = idx.normalize()
    times = idx.time

    prev_high = _prev_day_high(df, dates)
    vol_median_hour = _vol_median_by_hour(df, dates, times, median_window)
    vol_ratio = df["volume"] / vol_median_hour
    breakout_dist = df["close"] - prev_high

    out = pd.DataFrame(index=idx)
    out["prev_high"] = prev_high
    out["vol_median_hour"] = vol_median_hour
    out["vol_ratio"] = vol_ratio
    out["breakout_dist"] = breakout_dist
    out["hour_frac"] = idx.hour + idx.minute / 60.0
    return out


def generate_signals(df, entry_window_start_hour, entry_window_end_hour, exit_hour, vol_mult, median_window):
    ind = indicators(df, entry_window_start_hour, entry_window_end_hour, exit_hour, vol_mult, median_window)
    prev_high = ind["prev_high"]
    vol_median_hour = ind["vol_median_hour"]

    idx = df.index
    dates = idx.normalize()
    hour = idx.hour
    minute = idx.minute

    in_window = (hour >= entry_window_start_hour) & (hour < entry_window_end_hour)
    breakout = df["close"] > prev_high
    vol_ok = df["volume"] > (vol_mult * vol_median_hour)

    raw_entry = breakout & in_window & vol_ok & prev_high.notna() & vol_median_hour.notna()
    raw_entry = raw_entry.fillna(False)

    dates_series = pd.Series(dates, index=idx)
    cum_count = raw_entry.groupby(dates_series).cumsum()
    entries = raw_entry & (cum_count == 1)

    time_exit = (hour == exit_hour) & (minute == 0)
    stop_exit = (df["close"] < prev_high) & prev_high.notna()
    exits = time_exit | stop_exit

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits