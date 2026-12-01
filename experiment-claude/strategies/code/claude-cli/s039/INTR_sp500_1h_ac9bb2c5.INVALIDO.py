import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_vol": (10, 60, "int"),        # sesiones para la vol. de retornos diarios
    "k_debil": (0.2, 2.0, "float"),  # umbral de debilidad intradía (en std diarias)
    "n_trend": (10, 100, "int"),     # barras de 1h para el filtro de tendencia
    "k_stop": (0.5, 4.0, "float"),   # multiplicador del stop (en std de retornos 1h)
    "n_vol_h": (10, 60, "int"),      # barras de 1h para la vol. de retornos horarios
}


def _day_key(df):
    # Clave de día de calendario para agrupar las barras intradía por sesión.
    return pd.Series(df.index.date, index=df.index)


def indicators(df, n_vol, k_debil, n_trend, k_stop, n_vol_h):
    close = df["close"]
    low = df["low"]
    day_key = _day_key(df)

    # Posición de cada barra dentro de su día, contada desde el final:
    # 0 = última barra de la sesión, 1 = barra que la precede (barra de entrada).
    rank_from_end = df.groupby(day_key).cumcount(ascending=False)
    is_entry_bar = (rank_from_end == 1).astype(float)
    is_last_bar = (rank_from_end == 0).astype(float)

    # Cierre diario y cierre del día anterior (sin fuga: el día anterior ya cerró).
    daily_close = close.groupby(day_key).last()
    prev_day_close_by_day = daily_close.shift(1)
    prev_day_close = day_key.map(prev_day_close_by_day)
    prev_day_close.index = df.index

    # Retorno de la sesión en curso hasta la barra actual.
    session_return = (close - prev_day_close) / prev_day_close

    # Volatilidad de los retornos diarios de las n_vol sesiones ANTERIORES
    # (shift(1) excluye el retorno del día en curso, que aún no ha cerrado).
    daily_ret = daily_close.pct_change()
    daily_vol_by_day = daily_ret.rolling(n_vol).std().shift(1)
    session_vol = day_key.map(daily_vol_by_day)
    session_vol.index = df.index

    # Desequilibrio normalizado: negativo y grande en magnitud = debilidad fuerte.
    session_z = session_return / session_vol

    # Filtro de tendencia estructural.
    sma_trend = close.rolling(n_trend).mean()

    # Volatilidad de los retornos horarios (para el stop).
    hourly_ret = close.pct_change()
    hourly_vol = hourly_ret.rolling(n_vol_h).std()

    # Nivel de stop fijado en la barra de entrada y propagado durante el resto
    # del día (solo hacia adelante, dentro de la misma sesión).
    entry_condition_raw = (session_z < -k_debil) & (close > sma_trend) & (is_entry_bar == 1)
    stop_at_entry = pd.Series(np.nan, index=df.index)
    stop_at_entry[entry_condition_raw] = (
        low[entry_condition_raw] - k_stop * hourly_vol[entry_condition_raw]
    )
    active_stop = stop_at_entry.groupby(day_key).ffill()

    out = pd.DataFrame(index=df.index)
    out["session_return"] = session_return
    out["session_vol"] = session_vol
    out["session_z"] = session_z
    out["sma_trend"] = sma_trend
    out["hourly_vol"] = hourly_vol
    out["active_stop"] = active_stop
    out["is_entry_bar"] = is_entry_bar
    out["is_last_bar"] = is_last_bar
    return out


def generate_signals(df, n_vol, k_debil, n_trend, k_stop, n_vol_h):
    ind = indicators(df, n_vol, k_debil, n_trend, k_stop, n_vol_h)
    close = df["close"]
    low = df["low"]

    is_entry_bar = ind["is_entry_bar"] == 1
    is_last_bar = ind["is_last_bar"] == 1

    weakness = ind["session_z"] < -k_debil
    uptrend = close > ind["sma_trend"]

    entries = is_entry_bar & weakness & uptrend
    entries = entries.fillna(False)

    stop_hit = ind["active_stop"].notna() & (low < ind["active_stop"])
    exits = is_last_bar.fillna(False) | stop_hit.fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits