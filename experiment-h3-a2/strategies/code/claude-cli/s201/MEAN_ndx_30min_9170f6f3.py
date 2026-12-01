import pandas as pd
import numpy as np

PARAM_SPACE = {
    "d_umbral": (0.3, 2.0, "float"),
    "ma_len": (20, 150, "int"),
    "low_n": (5, 60, "int"),
    "stop_atr": (0.3, 3.0, "float"),
    "atr_n": (5, 30, "int"),
}

_US_OPEN_HOUR = 14
_US_OPEN_MINUTE = 30


def _atr(df, atr_n):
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
    return tr.rolling(atr_n, min_periods=atr_n).mean()


def _us_session_mask(df):
    idx = df.index
    is_after_open = (idx.hour > _US_OPEN_HOUR) | (
        (idx.hour == _US_OPEN_HOUR) & (idx.minute >= _US_OPEN_MINUTE)
    )
    return pd.Series(is_after_open, index=idx)


def indicators(df, d_umbral, ma_len, low_n, stop_atr, atr_n):
    open_ = df["open"]
    close = df["close"]
    low = df["low"]

    atr = _atr(df, atr_n)
    sma = close.rolling(ma_len, min_periods=ma_len).mean()
    prior_low_min = low.shift(1).rolling(low_n, min_periods=low_n).min()

    day = pd.Series(df.index.normalize(), index=df.index)
    us_session = _us_session_mask(df)

    # primer bar de cada dia dentro de la ventana americana (>=14:30 CET)
    us_bar_num = us_session.groupby(day).cumsum()
    is_open_bar = us_session & (us_bar_num == 1)

    # valores de la barra de apertura, propagados al resto de la sesion del dia
    open_sesion = open_.where(is_open_bar).groupby(day).ffill()
    close_or = close.where(is_open_bar).groupby(day).ffill()
    low_or = low.where(is_open_bar).groupby(day).ffill()
    atr_or = atr.where(is_open_bar).groupby(day).ffill()
    prior_low_min_or = prior_low_min.where(is_open_bar).groupby(day).ffill()

    displacement = (close_or - open_sesion) / atr_or
    stop_level = low_or - stop_atr * atr_or

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["sma"] = sma
    out["prior_low_min"] = prior_low_min
    out["us_session"] = us_session
    out["is_open_bar"] = is_open_bar
    out["open_sesion"] = open_sesion
    out["close_or"] = close_or
    out["low_or"] = low_or
    out["prior_low_min_or"] = prior_low_min_or
    out["displacement"] = displacement
    out["stop_level"] = stop_level
    return out


def generate_signals(df, d_umbral, ma_len, low_n, stop_atr, atr_n):
    ind = indicators(df, d_umbral, ma_len, low_n, stop_atr, atr_n)
    close = df["close"]

    day = pd.Series(df.index.normalize(), index=df.index)

    trend_ok = close > ind["sma"]
    displacement_ok = ind["displacement"] < -d_umbral
    not_new_low = ind["low_or"] > ind["prior_low_min_or"]

    entries = (
        ind["is_open_bar"] & displacement_ok & trend_ok & not_new_low
    ).fillna(False)

    stop_hit = (
        ind["us_session"]
        & (~ind["is_open_bar"])
        & (close < ind["stop_level"])
    )

    bars_left_in_day = day.groupby(day).cumcount(ascending=False)
    is_last_bar_of_day = bars_left_in_day == 0
    day_close_exit = ind["us_session"] & is_last_bar_of_day

    exits = (stop_hit | day_close_exit).fillna(False)

    return entries.astype(bool), exits.astype(bool)