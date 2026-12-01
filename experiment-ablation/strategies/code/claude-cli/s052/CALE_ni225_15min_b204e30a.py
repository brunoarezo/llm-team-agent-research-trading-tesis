import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "gap_atr_mult": (0.2, 1.6, "float"),
    "k_bars": (2, 8, "int"),
    "atr_period": (5, 30, "int"),
    "stop_atr_mult": (0.1, 0.5, "float"),
    "time_stop_bars": (4, 16, "int"),
}


def _daily_reference_series(df, atr_period):
    """Construye, a nivel diario, el open/close/ATR de CADA sesion y los
    valores de la sesion ANTERIOR ya conocidos (shift(1)) para poder usarlos
    sin fuga de informacion en cualquier barra de la sesion actual."""
    session_date = pd.Series(df.index.normalize(), index=df.index)

    grp = df.groupby(session_date)
    daily_open = grp["open"].first()
    daily_high = grp["high"].max()
    daily_low = grp["low"].min()
    daily_close = grp["close"].last()

    prev_daily_close = daily_close.shift(1)
    tr = pd.concat(
        [
            daily_high - daily_low,
            (daily_high - prev_daily_close).abs(),
            (daily_low - prev_daily_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_daily = tr.rolling(atr_period, min_periods=atr_period).mean()

    # Lo unico permitido para operar "hoy" es lo que ya cerro AYER.
    atr_daily_known = atr_daily.shift(1)
    prev_session_close = daily_close.shift(1)

    return session_date, daily_open, prev_session_close, atr_daily_known


def indicators(df, gap_atr_mult, k_bars, atr_period, stop_atr_mult, time_stop_bars):
    session_date, daily_open, prev_close_daily, atr_daily_known = _daily_reference_series(
        df, atr_period
    )

    session_open = session_date.map(daily_open)
    prev_session_close = session_date.map(prev_close_daily)
    atr_ref = session_date.map(atr_daily_known)

    gap = session_open / prev_session_close - 1.0
    gap_threshold = -gap_atr_mult * atr_ref / session_open

    bar_in_session = df.groupby(session_date).cumcount()
    running_low = df.groupby(session_date)["low"].cummin()

    is_within_k = bar_in_session <= (k_bars - 1)
    low_first_k = running_low.where(is_within_k).groupby(session_date).ffill()

    broke_below_open = (low_first_k < session_open).astype(float)

    prev_close_bar = df["close"].shift(1)
    prev_high_bar = df["high"].shift(1)

    stop_level = low_first_k - stop_atr_mult * atr_ref

    out = pd.DataFrame(index=df.index)
    out["session_open"] = session_open
    out["prev_session_close"] = prev_session_close
    out["atr_ref"] = atr_ref
    out["gap"] = gap
    out["gap_threshold"] = gap_threshold
    out["bar_in_session"] = bar_in_session
    out["low_first_k"] = low_first_k
    out["broke_below_open"] = broke_below_open
    out["prev_close_bar"] = prev_close_bar
    out["prev_high_bar"] = prev_high_bar
    out["stop_level"] = stop_level
    out["time_stop_bars"] = float(time_stop_bars)
    return out


def generate_signals(df, gap_atr_mult, k_bars, atr_period, stop_atr_mult, time_stop_bars):
    ind = indicators(df, gap_atr_mult, k_bars, atr_period, stop_atr_mult, time_stop_bars)
    session_date = pd.Series(df.index.normalize(), index=df.index)

    k_bars_done = ind["bar_in_session"] >= (k_bars - 1)
    gap_ok = ind["gap"] < ind["gap_threshold"]
    broke_ok = ind["low_first_k"] < ind["session_open"]
    absorption = df["close"] > ind["prev_high_bar"]

    raw_entry = (k_bars_done & gap_ok & broke_ok & absorption).fillna(False)

    # Solo se dispara una vez por sesion: la primera barra de absorcion.
    first_hit = raw_entry.groupby(session_date).cumsum() == 1
    entries = (raw_entry & first_hit).fillna(False).astype(bool)

    time_exit = ind["bar_in_session"] >= time_stop_bars
    target_exit = df["high"] >= ind["prev_session_close"]
    stop_exit = df["low"] <= ind["stop_level"]

    exits = (time_exit | target_exit | stop_exit).fillna(False).astype(bool)

    return entries, exits