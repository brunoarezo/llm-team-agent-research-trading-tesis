import pandas as pd
import numpy as np

PARAM_SPACE = {
    "caida_max": (0.5, 3.0, "float"),
    "vent_vol": (10, 60, "int"),
    "vent_tend": (5, 40, "int"),
    "hora_cierre_eeuu": (19, 22, "int"),
    "hora_apertura_eeuu": (13, 16, "int"),
}


def _session_markers(df, hora_apertura_eeuu, hora_cierre_eeuu):
    hours = df.index.hour
    es_cierre = hours == hora_cierre_eeuu
    es_apertura = hours == hora_apertura_eeuu
    return es_cierre, es_apertura


def indicators(df, caida_max, vent_vol, vent_tend, hora_cierre_eeuu, hora_apertura_eeuu):
    close = df["close"]
    es_cierre, es_apertura = _session_markers(df, hora_apertura_eeuu, hora_cierre_eeuu)

    fecha_sesion = df.index.normalize()
    df_aux = pd.DataFrame(index=df.index)
    df_aux["fecha_sesion"] = fecha_sesion
    df_aux["close"] = close
    df_aux["es_apertura"] = es_apertura

    # Precio de apertura de la sesión EEUU (primera barra posterior/igual a la hora de apertura), propagado hacia adelante solo dentro del día
    precio_apertura_sesion = close.where(es_apertura)
    precio_apertura_sesion = precio_apertura_sesion.groupby(fecha_sesion).ffill()
    # anular valores de días anteriores (si el día actual aun no tuvo apertura, no debe heredar de otro día)
    primer_valido_por_dia = precio_apertura_sesion.groupby(fecha_sesion).transform(
        lambda s: s.notna().cummax()
    )
    precio_apertura_sesion = precio_apertura_sesion.where(primer_valido_por_dia)

    # Retorno de sesion EEUU en curso, medido en cada barra de cierre candidata
    retorno_sesion = close / precio_apertura_sesion - 1.0

    # Serie de retornos de sesion solo en las barras de cierre (una observacion por dia habil)
    retorno_en_cierre = retorno_sesion.where(es_cierre)
    # Para calcular la volatilidad historica de esos retornos, extraemos solo esas observaciones,
    # calculamos rolling std con barras ya cerradas (shift para no usar el dato del propio dia),
    # y reindexamos de vuelta a la serie completa.
    serie_cierres = retorno_en_cierre.dropna()
    vol_sesiones = serie_cierres.rolling(window=vent_vol, min_periods=max(5, vent_vol // 3)).std()
    vol_sesiones_shift = vol_sesiones.shift(1)  # no incluye la sesion actual
    vol_sesiones_en_df = vol_sesiones_shift.reindex(df.index)
    vol_sesiones_en_df = vol_sesiones_en_df.ffill()

    # Media movil de cierres de sesion previos (tendencia), calculada sobre los cierres de sesion
    # ya conocidos (shift 1 para excluir el cierre actual) y reindexada/ffill a toda la serie.
    media_tendencia = serie_cierres_close = close.where(es_cierre).dropna()
    media_tend_calc = media_tendencia.rolling(window=vent_tend, min_periods=max(3, vent_tend // 3)).mean()
    media_tend_shift = media_tend_calc.shift(1)
    media_tend_en_df = media_tend_shift.reindex(df.index).ffill()

    out = pd.DataFrame(index=df.index)
    out["es_cierre_eeuu"] = es_cierre
    out["es_apertura_eeuu"] = es_apertura
    out["retorno_sesion"] = retorno_sesion
    out["vol_sesiones_hist"] = vol_sesiones_en_df
    out["umbral_caida"] = -caida_max * vol_sesiones_en_df
    out["media_tendencia"] = media_tend_en_df
    out["close"] = close

    return out


def generate_signals(df, caida_max, vent_vol, vent_tend, hora_cierre_eeuu, hora_apertura_eeuu):
    ind = indicators(df, caida_max, vent_vol, vent_tend, hora_cierre_eeuu, hora_apertura_eeuu)

    es_cierre = ind["es_cierre_eeuu"]
    es_apertura = ind["es_apertura_eeuu"]

    no_estres = ind["retorno_sesion"] > ind["umbral_caida"]
    estructura_alcista = ind["close"] > ind["media_tendencia"]

    condiciones_validas = ind["vol_sesiones_hist"].notna() & ind["media_tendencia"].notna()

    entries = es_cierre & no_estres & estructura_alcista & condiciones_validas
    entries = entries.fillna(False)

    exits = es_apertura.fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits