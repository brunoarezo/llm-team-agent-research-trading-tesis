import pandas as pd
import numpy as np

PARAM_SPACE = {
    "range_mult": (0.2, 1.2, "float"),
    "lookback_days": (5, 40, "int"),
    "hold_bars": (2, 20, "int"),
    "stop_atr": (0.5, 4.0, "float"),
}

EUROPE_START_HOUR = 7
EUROPE_END_HOUR = 12
US_OPEN_HOUR = 13


def _session_aggregates(df, lookback_days):
    idx = df.index
    hours = idx.hour
    dates = idx.normalize()

    europe_mask = (hours >= EUROPE_START_HOUR) & (hours <= EUROPE_END_HOUR)
    us_open_mask = hours == US_OPEN_HOUR

    eur_frame = pd.DataFrame(
        {
            "date": dates[europe_mask],
            "high": df["high"].values[europe_mask],
            "low": df["low"].values[europe_mask],
            "close": df["close"].values[europe_mask],
        }
    )

    grp = eur_frame.groupby("date")
    day_high = grp["high"].max()
    day_low = grp["low"].min()
    day_range = day_high - day_low
    day_close_first = grp["close"].first()
    day_close_last = grp["close"].last()
    day_return = day_close_last - day_close_first

    day_range_median_hist = (
        day_range.rolling(lookback_days, min_periods=lookback_days).median().shift(1)
    )

    day_key = pd.Series(dates, index=idx)
    range_today = day_key.map(day_range)
    median_hist_today = day_key.map(day_range_median_hist)
    return_today = day_key.map(day_return)

    range_today = range_today.where(us_open_mask)
    median_hist_today = median_hist_today.where(us_open_mask)
    return_today = return_today.where(us_open_mask)

    return range_today, median_hist_today, return_today, us_open_mask


def _atr14(df):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr.rolling(14, min_periods=14).mean()


def indicators(df, range_mult, lookback_days, hold_bars, stop_atr):
    range_today, median_hist_today, return_today, us_open_mask = _session_aggregates(
        df, lookback_days
    )
    atr14 = _atr14(df)

    contained = (range_today < range_mult * median_hist_today).astype(float)
    non_negative_return = (return_today >= 0).astype(float)
    is_us_open = us_open_mask.astype(float)

    out = pd.DataFrame(index=df.index)
    out["europe_range_today"] = range_today
    out["europe_range_median_hist"] = median_hist_today
    out["europe_return_today"] = return_today
    out["atr14"] = atr14
    out["is_us_open_hour"] = is_us_open
    out["is_range_contained"] = contained
    out["is_return_non_negative"] = non_negative_return
    return out


def generate_signals(df, range_mult, lookback_days, hold_bars, stop_atr):
    ind = indicators(df, range_mult, lookback_days, hold_bars, stop_atr)
    atr14 = ind["atr14"]

    raw_entry = (
        (ind["is_us_open_hour"] > 0)
        & (ind["is_range_contained"] > 0)
        & (ind["is_return_non_negative"] > 0)
        & atr14.notna()
    )

    n = len(df)
    entries_out = np.zeros(n, dtype=bool)
    exits_out = np.zeros(n, dtype=bool)

    raw_entry_arr = raw_entry.to_numpy()
    close_arr = df["close"].to_numpy(dtype=float)
    low_arr = df["low"].to_numpy(dtype=float)
    atr_arr = atr14.to_numpy(dtype=float)

    in_position = False
    entry_price = 0.0
    entry_atr = 0.0
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            stop_level = entry_price - stop_atr * entry_atr
            if low_arr[i] <= stop_level or bars_held >= hold_bars:
                exits_out[i] = True
                in_position = False
        else:
            if raw_entry_arr[i] and not np.isnan(atr_arr[i]):
                entries_out[i] = True
                in_position = True
                entry_price = close_arr[i]
                entry_atr = atr_arr[i]
                bars_held = 0

    entries = pd.Series(entries_out, index=df.index)
    exits = pd.Series(exits_out, index=df.index)
    return entries, exits