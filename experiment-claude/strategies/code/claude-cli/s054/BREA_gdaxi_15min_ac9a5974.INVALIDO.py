import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "open_win": (3, 20, "int"),
    "range_cap": (0.3, 3.0, "float"),
    "vol_k": (0.5, 3.0, "float"),
    "stop_k": (0.2, 3.0, "float"),
}

NIGHT_START_MIN = 18 * 60   # 18:00
DAY_OPEN_MIN = 8 * 60       # 08:00
DAY_CLOSE_MIN = 18 * 60     # 18:00 (exclusivo, fin de la sesion europea)
BAR_MIN = 15


def _session_date(idx):
    minute_of_day = idx.hour * 60 + idx.minute
    dates = pd.Series(idx.normalize(), index=idx)
    session_date = dates.copy()
    late_mask = minute_of_day >= NIGHT_START_MIN
    session_date[late_mask] = dates[late_mask] + pd.Timedelta(days=1)
    return session_date, minute_of_day


def _daily_atr_prev(df, n=20):
    daily = df.resample("D").agg({"open": "first", "high": "max",
                                   "low": "min", "close": "last"})
    daily = daily.dropna(subset=["open", "high", "low", "close"])
    prev_close = daily["close"].shift(1)
    tr = pd.concat([
        daily["high"] - daily["low"],
        (daily["high"] - prev_close).abs(),
        (daily["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(n, min_periods=n).mean()
    # shift(1): solo se conoce con el cierre del dia anterior, nunca el propio dia
    return atr.shift(1)


def indicators(df, open_win, range_cap, vol_k, stop_k):
    idx = df.index
    session_date, minute_of_day = _session_date(idx)

    is_night = pd.Series((minute_of_day >= NIGHT_START_MIN) | (minute_of_day < DAY_OPEN_MIN), index=idx)
    is_day = pd.Series((minute_of_day >= DAY_OPEN_MIN) & (minute_of_day < DAY_CLOSE_MIN), index=idx)

    high_night = df["high"].where(is_night)
    low_night = df["low"].where(is_night)
    night_high = high_night.groupby(session_date).transform("max")
    night_low = low_night.groupby(session_date).transform("min")
    night_range = night_high - night_low

    day_bar_num = is_day.astype(int).groupby(session_date).cumsum()

    atr_daily_prev = _daily_atr_prev(df, 20)
    atr_daily_aligned = session_date.map(atr_daily_prev)

    prev_close_15 = df["close"].shift(1)
    tr15 = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close_15).abs(),
        (df["low"] - prev_close_15).abs(),
    ], axis=1).max(axis=1)
    atr15 = tr15.rolling(20, min_periods=20).mean()

    vol_avg_tod = df.groupby(minute_of_day)["volume"].transform(
        lambda s: s.shift(1).rolling(20, min_periods=5).mean()
    )

    stop_level = night_high - stop_k * atr15

    out = pd.DataFrame(index=idx)
    out["session_date"] = session_date
    out["is_day"] = is_day.astype(float)
    out["day_bar_num"] = day_bar_num.astype(float)
    out["night_high"] = night_high
    out["night_low"] = night_low
    out["night_range"] = night_range
    out["atr_daily_prev"] = atr_daily_aligned
    out["atr15"] = atr15
    out["vol_avg_tod"] = vol_avg_tod
    out["stop_level"] = stop_level
    out["range_ok"] = (night_range < range_cap * atr_daily_aligned).astype(float)
    out["vol_ok"] = (df["volume"] > vol_k * vol_avg_tod).astype(float)
    out["window_ok"] = ((day_bar_num >= 1) & (day_bar_num <= open_win)).astype(float)
    return out


def generate_signals(df, open_win, range_cap, vol_k, stop_k):
    ind = indicators(df, open_win, range_cap, vol_k, stop_k)
    idx = df.index

    session_date = ind["session_date"]
    is_day = ind["is_day"] > 0.5
    window_ok = ind["window_ok"] > 0.5

    cond_breakout = df["close"] > ind["night_high"]
    cond_range = ind["night_range"] < (range_cap * ind["atr_daily_prev"])
    cond_vol = df["volume"] > (vol_k * ind["vol_avg_tod"])

    valid = ind["night_range"].notna() & ind["atr_daily_prev"].notna() & ind["vol_avg_tod"].notna()

    raw_entry = is_day & window_ok & cond_breakout & cond_range & cond_vol & valid
    raw_entry = raw_entry.fillna(False)

    # maximo una entrada por dia: solo la primera barra valida de cada sesion
    entry_rank = raw_entry.astype(int).groupby(session_date).cumsum()
    entries = raw_entry & (entry_rank == 1)

    minute_of_day = idx.hour * 60 + idx.minute
    last_day_bar = pd.Series(minute_of_day == (NIGHT_START_MIN - BAR_MIN), index=idx) & is_day

    exit_stop = is_day & (df["low"] <= ind["stop_level"]) & ind["stop_level"].notna()

    exits = (last_day_bar | exit_stop).fillna(False)

    entries = entries.reindex(idx).fillna(False).astype(bool)
    exits = exits.reindex(idx).fillna(False).astype(bool)

    return entries, exits