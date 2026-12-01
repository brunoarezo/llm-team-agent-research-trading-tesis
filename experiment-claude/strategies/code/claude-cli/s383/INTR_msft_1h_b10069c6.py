import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_retorno": (0.15, 1.2, "float"),
    "n_media": (10, 60, "int"),
    "n_atr": (10, 30, "int"),
    "posicion_rango": (0.5, 0.9, "float"),
    "barras_sesion": (5, 9, "int"),
}


def _session_id(index):
    return pd.Series(index.date, index=index)


def indicators(df, umbral_retorno, n_media, n_atr, posicion_rango, barras_sesion):
    sess = _session_id(df.index)

    # Posición dentro de la sesión (0 = primera barra del día)
    bar_pos = sess.groupby(sess).cumcount()
    bar_pos.index = df.index

    # Apertura de la primera barra de cada sesión
    session_open = df["open"].groupby(sess.values).transform("first")

    # Proxy diario de ATR: construimos un rango diario aproximado con
    # agregados de sesiones YA COMPLETAS (usando shift de día, no de barra),
    # para no mezclar la sesión en curso en su propio ATR.
    daily_high = df["high"].groupby(sess.values).transform("max")
    daily_low = df["low"].groupby(sess.values).transform("min")
    daily_close = df["close"].groupby(sess.values).transform("last")

    # Serie diaria única (una fila por sesión) para calcular ATR de 20 sesiones
    daily_df = pd.DataFrame({
        "high": daily_high,
        "low": daily_low,
        "close": daily_close,
    }, index=df.index)
    daily_unique = daily_df.groupby(sess.values).first()
    prev_close_daily = daily_unique["close"].shift(1)
    tr_daily = pd.concat([
        daily_unique["high"] - daily_unique["low"],
        (daily_unique["high"] - prev_close_daily).abs(),
        (daily_unique["low"] - prev_close_daily).abs(),
    ], axis=1).max(axis=1)
    atr_daily = tr_daily.rolling(n_atr, min_periods=n_atr).mean()
    # Se usa el ATR calculado con sesiones previas cerradas (shift 1) para no
    # incluir la sesión en curso en su propio promedio.
    atr_daily_prev = atr_daily.shift(1)
    atr_mapped = sess.map(atr_daily_prev)
    atr_mapped.index = df.index

    # Retorno de sesión hasta la barra actual (close actual vs open de la sesión)
    session_return = df["close"] - session_open

    # Rango acumulado de la sesión hasta la barra actual (alto-bajo intradía)
    session_high_so_far = df["high"].groupby(sess.values).cummax()
    session_low_so_far = df["low"].groupby(sess.values).cummin()
    rango = (session_high_so_far - session_low_so_far).replace(0, np.nan)
    pos_en_rango = (df["close"] - session_low_so_far) / rango

    media = df["close"].rolling(n_media, min_periods=n_media).mean()

    penultima = (bar_pos == (barras_sesion - 2))
    ultima = (bar_pos == (barras_sesion - 1))

    out = pd.DataFrame(index=df.index)
    out["bar_pos"] = bar_pos
    out["session_return"] = session_return
    out["atr_diario_prev"] = atr_mapped
    out["session_return_norm"] = session_return / atr_mapped
    out["pos_en_rango"] = pos_en_rango
    out["media"] = media
    out["es_penultima"] = penultima.astype(int)
    out["es_ultima"] = ultima.astype(int)
    return out


def generate_signals(df, umbral_retorno, n_media, n_atr, posicion_rango, barras_sesion):
    ind = indicators(df, umbral_retorno, n_media, n_atr, posicion_rango, barras_sesion)

    cond_retorno = ind["session_return_norm"] > umbral_retorno
    cond_pos_rango = ind["pos_en_rango"] > posicion_rango
    cond_tendencia = df["close"] > ind["media"]
    es_penultima = ind["es_penultima"] == 1
    es_ultima = ind["es_ultima"] == 1

    entries = es_penultima & cond_retorno & cond_pos_rango & cond_tendencia
    exits = es_ultima

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits