import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "dip_atr": (0.1, 2.0, "float"),
    "atr_lookback": (10, 80, "int"),
    "hold_bars": (1, 10, "int"),
}


def _daily_building_blocks(df, atr_lookback):
    """Builds strictly causal, day-level building blocks and maps them back
    onto the intraday bars. Every value used on a given calendar day is
    derived ONLY from days strictly before it (an explicit shift(1) at the
    daily level), so nothing from the still-open current day (nor from any
    future day) ever leaks into the computation."""
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    day_key = df.index.normalize()

    # Per-day aggregates (each day's aggregate uses only that day's own bars).
    daily_high = high.groupby(day_key).max()
    daily_low = low.groupby(day_key).min()
    daily_close = close.groupby(day_key).last()
    daily_count = close.groupby(day_key).size()

    prev_close = daily_close.shift(1)  # previous completed day's close
    tr = pd.concat(
        [
            daily_high - daily_low,
            (daily_high - prev_close).abs(),
            (daily_low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    lb = int(atr_lookback)
    daily_atr = tr.rolling(lb, min_periods=lb).mean()

    # Shift by one more full day: the value assigned to day d uses only
    # information available up through day d-1 (ATR itself already needs
    # tr up to day d-1 after this shift).
    daily_atr_prev = daily_atr.shift(1)
    daily_count_prev = daily_count.shift(1)

    atr_prev_mapped = daily_atr_prev.reindex(day_key).to_numpy()
    bars_prev_mapped = daily_count_prev.reindex(day_key).to_numpy()

    day_open = open_.groupby(day_key).transform("first")  # causal: first bar
    position_in_day = df.groupby(day_key).cumcount().to_numpy() + 1  # causal running count

    return day_key, day_open, atr_prev_mapped, bars_prev_mapped, position_in_day


def indicators(df, dip_atr, atr_lookback, hold_bars):
    close = df["close"]

    day_key, day_open, atr_prev_mapped, bars_prev_mapped, position_in_day = (
        _daily_building_blocks(df, atr_lookback)
    )

    weekday = df.index.weekday
    is_friday = pd.Series(weekday == 4, index=df.index)

    with np.errstate(invalid="ignore", divide="ignore"):
        atr_per_bar = atr_prev_mapped / bars_prev_mapped

    # ATR "projected to the bar": the daily ATR (known from past, completed
    # days only) scaled by how many bars have elapsed so far today.
    atr_bar = pd.Series(atr_per_bar, index=df.index) * position_in_day
    dip_threshold = dip_atr * atr_bar

    # Approximate "last bar of the day" without ever looking at today's own
    # future bars: compare bars elapsed so far (causal cumcount) against the
    # PREVIOUS completed day's total bar count (causal, shifted by one day).
    bars_prev_series = pd.Series(bars_prev_mapped, index=df.index)
    is_last_bar_of_day = (
        pd.Series(position_in_day, index=df.index) >= bars_prev_series
    ) & bars_prev_series.notna()

    out = pd.DataFrame(index=df.index)
    out["day_open"] = day_open
    out["atr_daily_prev"] = pd.Series(atr_prev_mapped, index=df.index)
    out["bars_prev_day"] = bars_prev_series
    out["position_in_day"] = position_in_day
    out["atr_bar"] = atr_bar
    out["dip_threshold"] = dip_threshold
    out["is_friday"] = is_friday.astype(float)
    out["is_last_bar_of_day"] = is_last_bar_of_day.astype(float)
    out["close_vs_open"] = close - day_open
    return out


def generate_signals(df, dip_atr, atr_lookback, hold_bars):
    close = df["close"]

    day_key, day_open, atr_prev_mapped, bars_prev_mapped, position_in_day = (
        _daily_building_blocks(df, atr_lookback)
    )

    weekday = df.index.weekday
    is_friday = pd.Series(weekday == 4, index=df.index)

    with np.errstate(invalid="ignore", divide="ignore"):
        atr_per_bar = atr_prev_mapped / bars_prev_mapped
    atr_bar = pd.Series(atr_per_bar, index=df.index) * position_in_day
    dip_threshold = dip_atr * atr_bar

    bars_prev_series = pd.Series(bars_prev_mapped, index=df.index)
    is_last_bar_of_day = (
        pd.Series(position_in_day, index=df.index) >= bars_prev_series
    ) & bars_prev_series.notna()

    valid = dip_threshold.notna()
    dip_condition = close < (day_open - dip_threshold)

    entries = (is_friday & valid & dip_condition).fillna(False)

    # Track bars elapsed since the most recent entry signal, without any
    # forward-looking operation: cumsum of past+current entries assigns a
    # rising "trade id" the moment an entry fires, and cumcount within that
    # id block counts bars since entry (0 on the entry bar itself).
    trade_id = entries.astype(int).cumsum()
    in_trade = trade_id > 0
    bars_in_trade = df.groupby(trade_id).cumcount()
    bars_in_trade = bars_in_trade.where(in_trade, 0)

    recovered = close >= day_open
    hold_exceeded = bars_in_trade >= int(hold_bars)

    exits = in_trade & (
        is_last_bar_of_day.fillna(False)
        | recovered.fillna(False)
        | hold_exceeded
        | (~is_friday)  # safety net: never carry a position past Friday
    )

    entries = entries.reindex(df.index).fillna(False).astype(bool)
    exits = exits.reindex(df.index).fillna(False).astype(bool)

    return entries, exits