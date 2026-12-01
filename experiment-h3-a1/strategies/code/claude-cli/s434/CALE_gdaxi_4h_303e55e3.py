import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hold_bars": (1, 8, "int"),
    "weak_atr": (0.0, 1.5, "float"),
    "atr_len": (10, 35, "int"),
}


def _daily_stats(df, atr_len):
    """Build daily OHLC aggregates and a daily ATR, using only bars up to
    and including each calendar day (fully causal at the end of that day)."""
    dates = df.index.normalize() if hasattr(df.index, "normalize") else pd.Series(
        [pd.Timestamp(ts).normalize() for ts in df.index], index=df.index
    )
    tmp = pd.DataFrame(
        {
            "open": df["open"].values,
            "high": df["high"].values,
            "low": df["low"].values,
            "close": df["close"].values,
        },
        index=df.index,
    )
    tmp["date"] = dates

    daily_open = tmp.groupby("date")["open"].first()
    daily_high = tmp.groupby("date")["high"].max()
    daily_low = tmp.groupby("date")["low"].min()
    daily_close = tmp.groupby("date")["close"].last()

    daily = pd.DataFrame(
        {"open": daily_open, "high": daily_high, "low": daily_low, "close": daily_close}
    )
    daily["weekday"] = pd.to_datetime(daily.index).weekday

    prev_close = daily["close"].shift(1)
    tr1 = daily["high"] - daily["low"]
    tr2 = (daily["high"] - prev_close).abs()
    tr3 = (daily["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    daily["atr"] = tr.rolling(atr_len, min_periods=atr_len).mean()

    daily["day_return"] = daily["close"] / daily["open"] - 1.0
    daily["weak_move"] = daily["open"] - daily["close"]

    return daily, dates


def _mapped_prev_day(df, atr_len):
    """For every bar, map the PREVIOUS completed trading day's stats and flag
    whether the bar is the first bar of a new calendar day (detected by
    comparing to the previous bar's date only -- no future information)."""
    daily, dates = _daily_stats(df, atr_len)
    prev = daily.shift(1)  # previous trading day's fully-known stats

    date_series = pd.Series(dates, index=df.index)
    prev_weekday = date_series.map(prev["weekday"])
    prev_return = date_series.map(prev["day_return"])
    prev_weak_move = date_series.map(prev["weak_move"])
    prev_atr = date_series.map(prev["atr"])

    prev_date_bar = date_series.shift(1)  # previous bar's date (past only)
    is_first_bar_of_day = (date_series != prev_date_bar)
    is_first_bar_of_day.iloc[0] = True

    return is_first_bar_of_day, prev_weekday, prev_return, prev_weak_move, prev_atr


def indicators(df, hold_bars, weak_atr, atr_len):
    is_first_bar_of_day, prev_weekday, prev_return, prev_weak_move, prev_atr = _mapped_prev_day(
        df, atr_len
    )

    out = pd.DataFrame(index=df.index)
    out["is_first_bar_of_day"] = is_first_bar_of_day.astype(float)
    out["prev_weekday"] = prev_weekday
    out["prev_day_return"] = prev_return
    out["prev_weak_move"] = prev_weak_move
    out["prev_atr"] = prev_atr
    out["weak_threshold"] = weak_atr * prev_atr
    return out


def generate_signals(df, hold_bars, weak_atr, atr_len):
    is_first_bar_of_day, prev_weekday, prev_return, prev_weak_move, prev_atr = _mapped_prev_day(
        df, atr_len
    )

    was_monday = prev_weekday == 0
    was_negative = prev_return < 0
    strong_enough = (weak_atr == 0.0) | (prev_weak_move > (weak_atr * prev_atr))

    entries = (is_first_bar_of_day & was_monday & was_negative & strong_enough).fillna(False)
    entries = entries.astype(bool)

    exits = entries.shift(hold_bars, fill_value=False).astype(bool)

    entries = entries.reindex(df.index, fill_value=False)
    exits = exits.reindex(df.index, fill_value=False)

    return entries, exits