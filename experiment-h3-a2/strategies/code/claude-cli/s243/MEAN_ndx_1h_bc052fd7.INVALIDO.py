import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "gap_atr": (0.3, 3.0, "float"),      # tamaño minimo del hueco bajista, en ATR horarios
    "stop_atr": (0.3, 3.0, "float"),     # distancia del stop bajo el minimo de la 1a barra, en ATR
    "vol_n": (5, 40, "int"),             # nº de sesiones previas para la mediana de volumen
    "body_frac": (0.2, 0.8, "float"),    # fraccion minima del rango de la 1a barra por encima del minimo
    "atr_period": (5, 30, "int"),        # periodo del ATR horario (sobre barras de sesion)
}

SESSION_FIRST_HOUR = 10  # cierre de la primera barra horaria de la sesion de contado (NY)
SESSION_LAST_HOUR = 16   # cierre de la ultima barra horaria de la sesion de contado (NY)


def _session_masks(df):
    hour = df.index.hour
    is_session = pd.Series((hour >= SESSION_FIRST_HOUR) & (hour <= SESSION_LAST_HOUR), index=df.index)
    is_first_bar = pd.Series(hour == SESSION_FIRST_HOUR, index=df.index) & is_session
    is_last_bar = pd.Series(hour == SESSION_LAST_HOUR, index=df.index) & is_session
    date = df.index.normalize()
    return is_session, is_first_bar, is_last_bar, date


def indicators(df, gap_atr, stop_atr, vol_n, body_frac, atr_period):
    is_session, is_first_bar, is_last_bar, date = _session_masks(df)

    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    # ---- ATR horario "implicito", calculado SOLO sobre un sub-serie DENSA
    #      de barras de sesion (nunca mezclando con barras nocturnas vacias,
    #      lo que rompe el rolling). El cierre previo usado en el TR es el
    #      de la barra de sesion anterior (nunca informacion futura).
    sess_close = close[is_session]
    sess_high = high[is_session]
    sess_low = low[is_session]
    prev_sess_close = sess_close.shift(1)
    tr_dense = pd.concat([
        (sess_high - sess_low),
        (sess_high - prev_sess_close).abs(),
        (sess_low - prev_sess_close).abs(),
    ], axis=1).max(axis=1)
    # shift(1) adicional: el ATR de referencia de una barra excluye su
    # propio rango, se basa solo en barras de sesion estrictamente pasadas.
    atr_dense = tr_dense.rolling(atr_period, min_periods=atr_period).mean().shift(1)

    first_bar_idx = df.index[is_first_bar]
    atr_ref_raw = pd.Series(np.nan, index=df.index)
    atr_ref_raw.loc[first_bar_idx] = atr_dense.reindex(first_bar_idx)

    # ---- Cierre de referencia: ultimo cierre de la sesion de contado
    #      del dia de negociacion ANTERIOR (nunca del dia en curso).
    last_close_by_day = close.where(is_last_bar).groupby(date).first().dropna().sort_index()
    c_prev_by_day = last_close_by_day.shift(1)
    first_bar_dates = date[is_first_bar.to_numpy()]
    c_prev_raw = pd.Series(np.nan, index=df.index)
    c_prev_raw.loc[first_bar_idx] = c_prev_by_day.reindex(first_bar_dates).to_numpy()

    # ---- Valores propios de la primera barra: solo se leen en su propia
    #      fila (una barra cerrada conoce sus propios OHLCV, no es futuro).
    low_first_raw = low.where(is_first_bar)
    high_first_raw = high.where(is_first_bar)
    close_first_raw = close.where(is_first_bar)
    vol_first_raw = volume.where(is_first_bar)

    # ---- Mediana de volumen de las vol_n primeras-barras ANTERIORES,
    #      calculada sobre la serie DENSA de solo-primeras-barras (evita
    #      que el rolling se rompa por las filas no-primera-barra, que
    #      son mayoria y quedarian NaN si se hiciera sobre la serie completa).
    first_bar_vol_dense = volume[is_first_bar]
    vol_median_dense = first_bar_vol_dense.shift(1).rolling(vol_n, min_periods=vol_n).median()
    vol_median_raw = pd.Series(np.nan, index=df.index)
    vol_median_raw.loc[vol_median_dense.index] = vol_median_dense

    # ---- Propagar hacia ADELANTE, dentro del mismo dia natural, los
    #      valores fijados en la primera barra, para poder evaluar la
    #      salida en las barras posteriores de la MISMA sesion. ffill solo
    #      usa datos de filas anteriores (mismo dia), nunca futuros; las
    #      filas nocturnas previas a la 1a barra quedan en NaN (no se llenan
    #      hacia atras).
    def _ffill_within_day(s):
        return s.groupby(date).ffill()

    atr_ref = _ffill_within_day(atr_ref_raw)
    c_prev = _ffill_within_day(c_prev_raw)
    low_first = _ffill_within_day(low_first_raw)
    high_first = _ffill_within_day(high_first_raw)
    close_first = _ffill_within_day(close_first_raw)
    vol_first = _ffill_within_day(vol_first_raw)
    vol_median_prev = _ffill_within_day(vol_median_raw)

    gap_atr_size = (c_prev - low_first) / atr_ref
    stop_level = low_first - stop_atr * atr_ref
    rng_first = high_first - low_first
    close_pos_in_range = (close_first - low_first) / rng_first

    out = pd.DataFrame(index=df.index)
    out["atr_ref"] = atr_ref
    out["c_prev"] = c_prev
    out["low_first_bar"] = low_first
    out["high_first_bar"] = high_first
    out["close_first_bar"] = close_first
    out["vol_first_bar"] = vol_first
    out["vol_median_prev"] = vol_median_prev
    out["gap_atr_size"] = gap_atr_size
    out["stop_level"] = stop_level
    out["close_pos_in_range"] = close_pos_in_range
    out["is_session"] = is_session.astype(float)
    out["is_first_bar"] = is_first_bar.astype(float)
    out["is_last_bar"] = is_last_bar.astype(float)
    return out


def generate_signals(df, gap_atr, stop_atr, vol_n, body_frac, atr_period):
    ind = indicators(df, gap_atr, stop_atr, vol_n, body_frac, atr_period)
    is_session, is_first_bar, is_last_bar, date = _session_masks(df)

    cond_gap = ind["gap_atr_size"] >= gap_atr
    cond_body = ind["close_pos_in_range"] > body_frac
    cond_vol = ind["vol_first_bar"] > ind["vol_median_prev"]

    entries = (is_first_bar & cond_gap & cond_body & cond_vol).fillna(False)

    exit_gap_closed = is_session & (df["close"] >= ind["c_prev"])
    exit_stop = is_session & (df["close"] < ind["stop_level"])
    exit_time = is_last_bar

    exits = (exit_gap_closed | exit_stop | exit_time).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits