import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_period": (10, 30, "int"),
    "atr_frac": (0.3, 1.3, "float"),
    "hold_bars": (4, 16, "int"),
    "stop_atr": (0.5, 4.0, "float"),
}


def indicators(df, atr_period, atr_frac, hold_bars, stop_atr):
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
    atr_hourly = tr.rolling(atr_period, min_periods=atr_period).mean()

    hours = df.index.hour
    dates = df.index.normalize()
    session_mask = (hours >= 8) & (hours < 21)

    session_high_masked = high.where(session_mask)
    session_low_masked = low.where(session_mask)
    session_high_cum = session_high_masked.groupby(dates).cummax().groupby(dates).ffill()
    session_low_cum = session_low_masked.groupby(dates).cummin().groupby(dates).ffill()
    prev_session_range = session_high_cum - session_low_cum

    daily_range = prev_session_range.groupby(dates).last()
    atr_daily = daily_range.rolling(atr_period, min_periods=atr_period).mean().shift(1)
    atr_daily_hourly = pd.Series(dates, index=df.index).map(atr_daily)

    range_ratio = prev_session_range / atr_daily_hourly

    session_close_raw = close.where(hours == 20)
    session_close_prev = session_close_raw.groupby(dates).ffill()

    out = pd.DataFrame(
        {
            "tr": tr,
            "atr_hourly": atr_hourly,
            "prev_session_range": prev_session_range,
            "atr_daily": atr_daily_hourly,
            "range_ratio": range_ratio,
            "session_close_prev": session_close_prev,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_period, atr_frac, hold_bars, stop_atr):
    ind = indicators(df, atr_period, atr_frac, hold_bars, stop_atr)

    hours = df.index.hour
    n = len(df)

    ratio = ind["range_ratio"].to_numpy()
    atr_hourly = ind["atr_hourly"].to_numpy()
    session_close_prev = ind["session_close_prev"].to_numpy()

    close = df["close"].to_numpy()
    low = df["low"].to_numpy()

    valid = ~np.isnan(ratio) & ~np.isnan(atr_hourly) & ~np.isnan(session_close_prev)
    raw_entry_cond = (
        (hours == 23)
        & valid
        & (ratio < atr_frac)
        & (close < session_close_prev)
    )

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0
    stop_price = np.nan

    for i in range(n):
        if in_position:
            bars_held += 1
            hit_stop = low[i] <= stop_price
            hit_time = hours[i] == 7
            hit_max_hold = bars_held >= hold_bars
            if hit_stop or hit_time or hit_max_hold:
                exits[i] = True
                in_position = False
                bars_held = 0
                stop_price = np.nan
                continue

        if (not in_position) and raw_entry_cond[i]:
            entries[i] = True
            in_position = True
            bars_held = 0
            stop_price = close[i] - stop_atr * atr_hourly[i]

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s