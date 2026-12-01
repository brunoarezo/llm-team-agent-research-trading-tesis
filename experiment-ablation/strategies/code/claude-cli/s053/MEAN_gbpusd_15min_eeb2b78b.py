import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k": (0.1, 2.0, "float"),
    "atr_period": (5, 40, "int"),
    "daily_atr_period": (10, 40, "int"),
    "min_range_atr_mult": (0.1, 1.5, "float"),
    "stop_atr_mult": (0.5, 4.0, "float"),
}

_T0700 = 7 * 60
_T1200 = 12 * 60
_T1330 = 13 * 60 + 30
_T2000 = 20 * 60


def _build_context(df, k, atr_period, daily_atr_period, min_range_atr_mult, stop_atr_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    day_key = pd.Series(df.index.date, index=df.index)
    minutes_of_day = pd.Series(df.index.hour * 60 + df.index.minute, index=df.index)

    session_mask = (minutes_of_day >= _T0700) & (minutes_of_day < _T1200)
    entry_window_mask = (minutes_of_day >= _T1330) & (minutes_of_day < _T2000)
    time_exit_mask = minutes_of_day == _T2000

    session_high_raw = high.where(session_mask)
    session_high = session_high_raw.groupby(day_key).cummax().groupby(day_key).ffill()

    session_low_raw = low.where(session_mask)
    session_low = session_low_raw.groupby(day_key).cummin().groupby(day_key).ffill()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr15 = tr.rolling(window=atr_period, min_periods=atr_period).mean()

    daily_high = high.groupby(day_key).max()
    daily_low = low.groupby(day_key).min()
    daily_close = close.groupby(day_key).last()
    daily_prev_close = daily_close.shift(1)
    daily_tr = pd.concat(
        [
            daily_high - daily_low,
            (daily_high - daily_prev_close).abs(),
            (daily_low - daily_prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    daily_atr = daily_tr.rolling(window=daily_atr_period, min_periods=daily_atr_period).mean()
    daily_atr_shifted = daily_atr.shift(1)
    daily_atr_avg = day_key.map(daily_atr_shifted)

    range_size = session_high - session_low
    min_range_required = min_range_atr_mult * daily_atr_avg
    entry_threshold = session_low - k * atr15
    stop_level = session_low - (k + stop_atr_mult) * atr15

    return {
        "day_key": day_key,
        "minutes_of_day": minutes_of_day,
        "entry_window_mask": entry_window_mask,
        "time_exit_mask": time_exit_mask,
        "session_high": session_high,
        "session_low": session_low,
        "atr15": atr15,
        "daily_atr_avg": daily_atr_avg,
        "range_size": range_size,
        "min_range_required": min_range_required,
        "entry_threshold": entry_threshold,
        "stop_level": stop_level,
    }


def indicators(df, k, atr_period, daily_atr_period, min_range_atr_mult, stop_atr_mult):
    ctx = _build_context(df, k, atr_period, daily_atr_period, min_range_atr_mult, stop_atr_mult)
    return pd.DataFrame(
        {
            "session_high": ctx["session_high"],
            "session_low": ctx["session_low"],
            "atr15": ctx["atr15"],
            "daily_atr_avg": ctx["daily_atr_avg"],
            "range_size": ctx["range_size"],
            "min_range_required": ctx["min_range_required"],
            "entry_threshold": ctx["entry_threshold"],
            "stop_level": ctx["stop_level"],
        },
        index=df.index,
    )


def generate_signals(df, k, atr_period, daily_atr_period, min_range_atr_mult, stop_atr_mult):
    ctx = _build_context(df, k, atr_period, daily_atr_period, min_range_atr_mult, stop_atr_mult)

    close = df["close"]
    day_key = ctx["day_key"]
    entry_window_mask = ctx["entry_window_mask"]
    time_exit_mask = ctx["time_exit_mask"]

    valid = (
        ctx["session_high"].notna()
        & ctx["session_low"].notna()
        & ctx["atr15"].notna()
        & ctx["daily_atr_avg"].notna()
    )

    condition = (
        (close < ctx["entry_threshold"])
        & entry_window_mask
        & (ctx["range_size"] >= ctx["min_range_required"])
        & valid
    )

    entries = condition & (condition.groupby(day_key).cumsum() == 1)

    exit_tp = (close >= ctx["session_low"]) & entry_window_mask & ctx["session_low"].notna()
    exit_stop = (close < ctx["stop_level"]) & entry_window_mask & ctx["stop_level"].notna()

    exits = exit_tp | exit_stop | time_exit_mask

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits