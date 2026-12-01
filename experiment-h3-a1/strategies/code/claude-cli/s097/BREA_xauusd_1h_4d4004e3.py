import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "asia_inicio": (0, 6, "int"),
    "asia_fin": (6, 11, "int"),
    "londres_fin": (12, 16, "int"),
    "buffer_k": (0.05, 0.6, "float"),
    "comp_k": (0.8, 2.0, "float"),
}

_COMP_N = 20
_EXIT_N = 4


def _asian_range(df, asia_inicio, asia_fin):
    hour = df.index.hour
    is_asia = (hour >= asia_inicio) & (hour < asia_fin)
    day = df.index.normalize()

    day_arr = day.values
    asia_high = pd.Series(np.where(is_asia, df["high"].values, np.nan), index=df.index)
    asia_low = pd.Series(np.where(is_asia, df["low"].values, np.nan), index=df.index)

    asia_high_by_day = asia_high.groupby(day_arr).transform(
        lambda s: s.ffill()
    )
    asia_low_by_day = asia_low.groupby(day_arr).transform(
        lambda s: s.ffill()
    )

    # Once asian session ends, the range is fixed for the rest of the day
    # (ffill within day already achieves this since is_asia stops updating)
    return asia_high_by_day, asia_low_by_day


def indicators(df, asia_inicio, asia_fin, londres_fin, buffer_k, comp_k):
    hour = df.index.hour
    day = df.index.normalize()

    asia_high, asia_low = _asian_range(df, asia_inicio, asia_fin)
    asia_width = asia_high - asia_low

    # Median of asian range width over last comp_n distinct sessions,
    # computed only from data available up to (not including) the current day.
    daily_width = asia_width.groupby(day.values).last()
    daily_width_median = daily_width.rolling(_COMP_N, min_periods=1).median().shift(1)
    width_median_series = daily_width_median.reindex(day.values)
    width_median_series.index = df.index

    is_london = (hour >= asia_fin) & (hour < londres_fin)

    breakout_level = asia_high + buffer_k * asia_width
    invalidation_level = asia_high

    trailing_low = df["low"].rolling(_EXIT_N, min_periods=1).min().shift(1)

    out = pd.DataFrame(index=df.index)
    out["asia_high"] = asia_high
    out["asia_low"] = asia_low
    out["asia_width"] = asia_width
    out["asia_width_median_prev"] = width_median_series
    out["is_london_window"] = is_london.astype(float)
    out["breakout_level"] = breakout_level
    out["invalidation_level"] = invalidation_level
    out["trailing_low"] = trailing_low
    out["regime_ok"] = (asia_width < comp_k * width_median_series).astype(float)
    return out


def generate_signals(df, asia_inicio, asia_fin, londres_fin, buffer_k, comp_k):
    ind = indicators(df, asia_inicio, asia_fin, londres_fin, buffer_k, comp_k)

    day = df.index.normalize()
    hour = df.index.hour

    is_london = ind["is_london_window"] > 0.5
    regime_ok = ind["regime_ok"] > 0.5
    breakout = df["close"] > ind["breakout_level"]
    valid_width = ind["asia_width"] > 0

    raw_entry_cond = is_london & regime_ok & breakout & valid_width & ind["asia_width_median_prev"].notna()

    # Only one entry per day: take the first True per day
    day_arr = day.values
    already_entered_today = pd.Series(raw_entry_cond.values, index=df.index).groupby(day_arr).cumsum()
    entries = raw_entry_cond & (already_entered_today == 1)

    # Exit conditions: trailing stop, invalidation (close back inside asian range below asia_high),
    # or forced close at last bar of the day
    is_last_bar_of_day = day_arr != np.roll(day_arr, -1)
    is_last_bar_of_day = pd.Series(is_last_bar_of_day, index=df.index)
    is_last_bar_of_day.iloc[-1] = True

    trailing_stop = df["close"] < ind["trailing_low"]
    invalidation = df["close"] < ind["invalidation_level"]

    exits = trailing_stop | invalidation | is_last_bar_of_day
    exits = exits.fillna(False)
    entries = entries.fillna(False)

    return entries, exits