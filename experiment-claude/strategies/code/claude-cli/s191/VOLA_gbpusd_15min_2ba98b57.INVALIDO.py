import pandas as pd
import numpy as np

PARAM_SPACE = {
    "asia_start_hour": (0, 5, "int"),
    "london_open_hour": (6, 14, "int"),
    "range_pct": (0.1, 0.9, "float"),
    "window_bars": (1, 12, "int"),
    "hold_bars": (2, 40, "int"),
}


def _asia_session_levels(df, asia_start_hour, london_open_hour):
    hour = df.index.hour
    day = df.index.normalize()

    asia_mask = (hour >= asia_start_hour) & (hour < london_open_hour)

    masked_high = df["high"].where(asia_mask)
    masked_low = df["low"].where(asia_mask)

    running_high = masked_high.groupby(day).cummax()
    running_low = masked_low.groupby(day).cummin()

    # ffill only INSIDE each calendar day: once the asian window closes the
    # range freezes and stays constant for the rest of that day. Nothing is
    # ever borrowed from a later day.
    asia_high = running_high.groupby(day).ffill()
    asia_low = running_low.groupby(day).ffill()

    london_or_later = hour >= london_open_hour
    bars_since_open = london_or_later.groupby(day).cumsum().where(london_or_later, 0)

    return day, asia_high, asia_low, bars_since_open


def indicators(df, asia_start_hour, london_open_hour, range_pct, window_bars, hold_bars):
    day, asia_high, asia_low, bars_since_open = _asia_session_levels(
        df, asia_start_hour, london_open_hour
    )

    asia_range = asia_high - asia_low
    asia_mid = (asia_high + asia_low) / 2.0

    # One frozen value per calendar day, used only to build the historical
    # population for the percentile filter. The per-bar asia_range column
    # above (already causal) is what actually drives the entry filter; this
    # daily series is only for comparing against the PAST 100 days via
    # rolling().shift(1), so today's own bar never leaks into its own
    # threshold.
    day_level_range = asia_range.groupby(day).last()
    range_threshold_daily = (
        day_level_range.rolling(100, min_periods=20).quantile(range_pct).shift(1)
    )
    range_threshold = pd.Series(range_threshold_daily.reindex(day).values, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["asia_high"] = asia_high
    out["asia_low"] = asia_low
    out["asia_mid"] = asia_mid
    out["asia_range"] = asia_range
    out["range_threshold"] = range_threshold
    out["bars_since_open"] = bars_since_open
    return out


def generate_signals(df, asia_start_hour, london_open_hour, range_pct, window_bars, hold_bars):
    ind = indicators(df, asia_start_hour, london_open_hour, range_pct, window_bars, hold_bars)
    day = df.index.normalize()
    day_series = pd.Series(day, index=df.index)

    in_window = (ind["bars_since_open"] >= 1) & (ind["bars_since_open"] <= window_bars)
    narrow_range = ind["asia_range"] <= ind["range_threshold"]
    breakout = df["close"] > ind["asia_high"]

    raw_entries = (in_window & narrow_range & breakout).fillna(False)

    # keep only the first qualifying bar of each trading day
    entries = raw_entries & (raw_entries.groupby(day_series).cumsum() == 1)
    entries = entries.fillna(False).astype(bool)

    exits = pd.Series(False, index=df.index)

    n = len(df)
    day_values = day_series.values
    close_values = df["close"].values
    mid_values = ind["asia_mid"].values
    entry_positions = np.flatnonzero(entries.values)

    for pos in entry_positions:
        current_day = day_values[pos]
        day_end = pos
        j = pos
        while j + 1 < n and day_values[j + 1] == current_day:
            j += 1
            day_end = j

        target = min(pos + hold_bars, day_end)

        exit_pos = target
        for k in range(pos + 1, target + 1):
            if close_values[k] < mid_values[k]:
                exit_pos = k
                break

        exits.iloc[exit_pos] = True

    exits = exits.astype(bool)
    return entries, exits