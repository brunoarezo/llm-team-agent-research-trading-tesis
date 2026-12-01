import pandas as pd
import numpy as np
import math

# Horas fijas de sesión (hora del servidor/broker), no parametrizadas:
# - Sesión americana: 13:00 a 21:00 (barra de cierre = la que abre a las 21:00
#   y cierra a las 22:00, último tramo horario de la sesión de Nueva York).
# - Apertura de la sesión europea siguiente: barra que abre a las 07:00.
US_SESSION_START_HOUR = 13
US_SESSION_CLOSE_HOUR = 21
EU_SESSION_OPEN_HOUR = 7
ATR_PERIOD = 14

PARAM_SPACE = {
    "tic_mult": (0.5, 1.5, "float"),
    "rango_mult": (0.5, 1.5, "float"),
    "n_sesiones": (5, 40, "int"),
    "stop_atr": (0.5, 4.0, "float"),
}


def _atr(df, period):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr.rolling(window=period, min_periods=period).mean()


def indicators(df, tic_mult, rango_mult, n_sesiones, stop_atr):
    hour = pd.Series(df.index.hour, index=df.index)
    in_us_session = (hour >= US_SESSION_START_HOUR) & (hour <= US_SESSION_CLOSE_HOUR)
    is_us_close = hour == US_SESSION_CLOSE_HOUR
    is_eu_open = hour == EU_SESSION_OPEN_HOUR

    session_date = pd.Series(df.index.date, index=df.index)
    session_key = session_date.where(in_us_session).ffill()

    vol_in_session = df["volume"].where(in_us_session, 0.0)
    high_in_session = df["high"].where(in_us_session)
    low_in_session = df["low"].where(in_us_session)

    # Acumulados causales dentro de cada sesión americana (se reinician con cada fecha nueva)
    cum_tick_vol = vol_in_session.groupby(session_key).cumsum().where(in_us_session)
    cum_high = high_in_session.groupby(session_key).cummax()
    cum_low = low_in_session.groupby(session_key).cummin()
    cum_range = (cum_high - cum_low).where(in_us_session)

    # Valor final de cada sesión, materializado solo en su barra de cierre
    session_tick_vol_close = cum_tick_vol.where(is_us_close)
    session_range_close = cum_range.where(is_us_close)

    closed_tick_vol = session_tick_vol_close.dropna()
    closed_range = session_range_close.dropna()

    # Media de las n_sesiones sesiones PREVIAS (shift(1) excluye la sesión actual)
    avg_tick_vol_prev = (
        closed_tick_vol.shift(1).rolling(window=n_sesiones, min_periods=n_sesiones).mean()
    )
    avg_range_prev = (
        closed_range.shift(1).rolling(window=n_sesiones, min_periods=n_sesiones).mean()
    )

    avg_tick_vol_n = avg_tick_vol_prev.reindex(df.index).ffill()
    avg_range_n = avg_range_prev.reindex(df.index).ffill()

    atr14 = _atr(df, ATR_PERIOD)

    out = pd.DataFrame(index=df.index)
    out["cum_tick_vol_session"] = cum_tick_vol
    out["cum_range_session"] = cum_range
    out["session_tick_vol_close"] = session_tick_vol_close
    out["session_range_close"] = session_range_close
    out["avg_tick_vol_n"] = avg_tick_vol_n
    out["avg_range_n"] = avg_range_n
    out["atr14"] = atr14
    out["is_us_close"] = is_us_close
    out["is_eu_open"] = is_eu_open
    return out


def generate_signals(df, tic_mult, rango_mult, n_sesiones, stop_atr):
    ind = indicators(df, tic_mult, rango_mult, n_sesiones, stop_atr)

    is_us_close = ind["is_us_close"]
    is_eu_open = ind["is_eu_open"]
    session_tick_vol = ind["session_tick_vol_close"]
    session_range = ind["session_range_close"]
    avg_tick_vol_n = ind["avg_tick_vol_n"]
    avg_range_n = ind["avg_range_n"]
    atr14 = ind["atr14"]

    vol_ok = (session_tick_vol < (tic_mult * avg_tick_vol_n)).fillna(False)
    range_ok = (session_range < (rango_mult * avg_range_n)).fillna(False)

    entry_condition = is_us_close & vol_ok & range_ok & avg_tick_vol_n.notna() & avg_range_n.notna() & atr14.notna()

    entries = pd.Series(False, index=df.index)
    entries.loc[entry_condition] = True

    scheduled_exit = is_eu_open.to_numpy()
    entries_arr = entries.to_numpy()
    close_arr = df["close"].to_numpy()
    atr_arr = atr14.to_numpy()

    n = len(df)
    exit_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    atr_at_entry = np.nan

    for i in range(n):
        if not in_position:
            if entries_arr[i]:
                in_position = True
                entry_price = close_arr[i]
                atr_at_entry = atr_arr[i]
        else:
            stop_hit = (not np.isnan(atr_at_entry)) and (
                close_arr[i] <= entry_price - stop_atr * atr_at_entry
            )
            if scheduled_exit[i] or stop_hit:
                exit_arr[i] = True
                in_position = False
                entry_price = np.nan
                atr_at_entry = np.nan

    exits = pd.Series(exit_arr, index=df.index)

    return entries, exits