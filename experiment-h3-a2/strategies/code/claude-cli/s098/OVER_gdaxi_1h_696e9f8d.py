import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_pos": (0.10, 0.50, "float"),
    "factor_atr_rango": (1.5, 4.0, "float"),
    "factor_atr_stop": (0.5, 2.0, "float"),
    "periodo_atr_diario": (10, 40, "int"),
    "periodo_atr_horario": (10, 40, "int"),
}


def _sesion_previa_stats(df, periodo_atr_diario):
    """Construye, por sesion (dia calendario), high/low/close/rango/close_pos
    y un ATR de 'periodo_atr_diario' sesiones, todo con datos ya cerrados.
    Devuelve tres Series (rango, close_pos, atr) desplazadas UNA sesion,
    de forma que en la fecha D contienen los valores de la sesion D-1
    (la ultima sesion completamente cerrada antes de D)."""
    fechas = pd.Series(df.index.date, index=df.index)

    daily_high = df["high"].groupby(fechas).max()
    daily_low = df["low"].groupby(fechas).min()
    daily_close = df["close"].groupby(fechas).last()

    daily_range = daily_high - daily_low
    daily_close_pos = (daily_close - daily_low) / daily_range.replace(0, np.nan)

    prev_close_daily = daily_close.shift(1)
    tr1 = daily_range
    tr2 = (daily_high - prev_close_daily).abs()
    tr3 = (daily_low - prev_close_daily).abs()
    daily_tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    ventana = max(int(periodo_atr_diario), 2)
    daily_atr = daily_tr.rolling(ventana, min_periods=ventana).mean()

    # Se desplazan una sesion: en la fila de la sesion D quedan los datos
    # de la sesion D-1, que ya esta cerrada por completo.
    rango_prev = daily_range.shift(1)
    close_pos_prev = daily_close_pos.shift(1)
    atr_prev = daily_atr.shift(1)

    return fechas, rango_prev, close_pos_prev, atr_prev


def _atr_horario(df, periodo_atr_horario):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    ventana = max(int(periodo_atr_horario), 2)
    return tr.rolling(ventana, min_periods=ventana).mean()


def indicators(df, umbral_pos, factor_atr_rango, factor_atr_stop,
                periodo_atr_diario, periodo_atr_horario):
    fechas, rango_prev, close_pos_prev, atr_diario_prev = _sesion_previa_stats(
        df, periodo_atr_diario
    )

    # Primera barra materializada de cada sesion (solo mira hacia atras).
    es_inicio_sesion = (fechas != fechas.shift(1)).fillna(True)

    # Se proyectan los estadisticos de la sesion previa (ya cerrada) sobre
    # todas las barras de la sesion actual; solo se usaran en la fila de
    # inicio de sesion.
    map_rango_prev = fechas.map(rango_prev)
    map_close_pos_prev = fechas.map(close_pos_prev)
    map_atr_diario_prev = fechas.map(atr_diario_prev)

    atr_h = _atr_horario(df, periodo_atr_horario)

    rango_umbral = factor_atr_rango * map_atr_diario_prev
    close_pos_umbral = pd.Series(umbral_pos, index=df.index)

    # Senal cruda de entrada (ver generate_signals para la version final,
    # incluida aqui para exponer el calculo continuo subyacente).
    condicion_entrada = (
        es_inicio_sesion
        & (map_close_pos_prev <= umbral_pos)
        & (map_rango_prev <= rango_umbral)
    ).fillna(False)

    precio_entrada = df["close"].where(condicion_entrada).ffill()
    nivel_stop = precio_entrada - factor_atr_stop * atr_h

    out = pd.DataFrame(index=df.index)
    out["es_inicio_sesion"] = es_inicio_sesion.astype(int)
    out["sesion_prev_rango"] = map_rango_prev
    out["sesion_prev_close_pos"] = map_close_pos_prev
    out["sesion_prev_atr_diario"] = map_atr_diario_prev
    out["rango_umbral"] = rango_umbral
    out["close_pos_umbral"] = close_pos_umbral
    out["atr_horario"] = atr_h
    out["precio_entrada_vigente"] = precio_entrada
    out["nivel_stop"] = nivel_stop
    return out


def generate_signals(df, umbral_pos, factor_atr_rango, factor_atr_stop,
                      periodo_atr_diario, periodo_atr_horario):
    fechas, rango_prev, close_pos_prev, atr_diario_prev = _sesion_previa_stats(
        df, periodo_atr_diario
    )

    es_inicio_sesion = (fechas != fechas.shift(1)).fillna(True)

    map_rango_prev = fechas.map(rango_prev)
    map_close_pos_prev = fechas.map(close_pos_prev)
    map_atr_diario_prev = fechas.map(atr_diario_prev)

    entries = (
        es_inicio_sesion
        & (map_close_pos_prev <= umbral_pos)
        & (map_rango_prev <= factor_atr_rango * map_atr_diario_prev)
        & map_atr_diario_prev.notna()
        & map_close_pos_prev.notna()
    ).fillna(False)

    # Salida "natural": la primera barra de la sesion siguiente a aquella
    # en la que se abrio la posicion.
    session_id = es_inicio_sesion.cumsum()
    entrada_en_sesion = pd.Series(
        np.where(entries.values, 1, 0), index=df.index
    ).groupby(session_id).max()
    entrada_sesion_anterior = entrada_en_sesion.shift(1).fillna(0)
    salida_natural = (
        es_inicio_sesion & session_id.map(entrada_sesion_anterior).fillna(0).astype(bool)
    )

    # Stop: el cierre cae mas de factor_atr_stop * ATR(periodo_atr_horario)
    # por debajo del precio de entrada vigente.
    atr_h = _atr_horario(df, periodo_atr_horario)
    precio_entrada = df["close"].where(entries).ffill()
    nivel_stop = precio_entrada - factor_atr_stop * atr_h
    stop_hit = (df["close"] < nivel_stop) & precio_entrada.notna()

    exits = (salida_natural | stop_hit).fillna(False)

    return entries.astype(bool), exits.astype(bool)