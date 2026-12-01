import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_period": (100, 300, "int"),
    "atr_period": (10, 30, "int"),
    "drop_threshold": (0.1, 0.7, "float"),
    "stop_mult": (0.5, 2.5, "float"),
}

_ENTRY_HOUR = 21   # última barra horaria completa del viernes antes del cierre semanal
_EXIT_HOUR = 12    # 12:00 UTC del lunes siguiente


def _true_range(high, low, close):
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def _atr(high, low, close, period):
    tr = _true_range(high, low, close)
    return tr.rolling(period, min_periods=period).mean()


def _compute(df, ma_period, atr_period, drop_threshold, stop_mult):
    idx = df.index
    dow = idx.dayofweek
    hour = idx.hour
    date = idx.normalize()

    daily = df.resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last"})
    daily = daily.dropna(subset=["close"])

    daily_atr = _atr(daily["high"], daily["low"], daily["close"], atr_period)
    daily_atr_prev = daily_atr.shift(1)
    daily_close_prev = daily["close"].shift(1)

    daily_atr_prev_h = pd.Series(daily_atr_prev.reindex(date, method="ffill").values, index=df.index)
    daily_close_prev_h = pd.Series(daily_close_prev.reindex(date, method="ffill").values, index=df.index)

    friday_open = df.groupby(date)["open"].transform("first")
    friday_drop = friday_open - df["close"]

    hourly_atr = _atr(df["high"], df["low"], df["close"], atr_period)
    ma = df["close"].rolling(ma_period, min_periods=ma_period).mean()

    is_friday_close_bar = (dow == 4) & (hour == _ENTRY_HOUR)
    cond_lower_than_thu = df["close"] < daily_close_prev_h
    cond_drop = friday_drop > (drop_threshold * daily_atr_prev_h)
    cond_trend = df["close"] > ma

    entries = (is_friday_close_bar & cond_lower_than_thu & cond_drop & cond_trend).fillna(False)

    entry_price = df["close"].where(entries).ffill()
    stop_level = entry_price - stop_mult * hourly_atr

    scheduled_exit = (dow == 0) & (hour == _EXIT_HOUR)
    weekend_window = pd.Series(dow, index=df.index).isin([5, 6, 0]) & ~(
        (pd.Series(dow, index=df.index) == 0) & (pd.Series(hour, index=df.index) >= _EXIT_HOUR)
    )
    stop_exit = (weekend_window & (df["low"] < stop_level)).fillna(False)

    exits = (scheduled_exit | stop_exit).fillna(False)

    return {
        "ma": ma,
        "daily_atr_prev": daily_atr_prev_h,
        "hourly_atr": hourly_atr,
        "friday_open": friday_open,
        "friday_drop": friday_drop,
        "daily_close_prev": daily_close_prev_h,
        "entry_price": entry_price,
        "stop_level": stop_level,
        "entries": entries,
        "exits": exits,
    }


def indicators(df, ma_period, atr_period, drop_threshold, stop_mult):
    r = _compute(df, ma_period, atr_period, drop_threshold, stop_mult)
    return pd.DataFrame(
        {
            "ma": r["ma"],
            "daily_atr_prev": r["daily_atr_prev"],
            "hourly_atr": r["hourly_atr"],
            "friday_open": r["friday_open"],
            "friday_drop": r["friday_drop"],
            "daily_close_prev": r["daily_close_prev"],
            "entry_price": r["entry_price"],
            "stop_level": r["stop_level"],
        },
        index=df.index,
    )


def generate_signals(df, ma_period, atr_period, drop_threshold, stop_mult):
    r = _compute(df, ma_period, atr_period, drop_threshold, stop_mult)
    entries = r["entries"].astype(bool)
    exits = r["exits"].astype(bool)
    return entries, exits