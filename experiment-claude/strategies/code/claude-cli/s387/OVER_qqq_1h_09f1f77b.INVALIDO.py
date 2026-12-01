import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_tendencia": (50, 300, "int"),     # periodo (en dias) de la media movil diaria de regimen
    "hora_entrada": (12, 22, "int"),     # hora del dia (columna hour del indice) que marca la ULTIMA barra de la sesion regular
    "hora_salida": (4, 11, "int"),       # hora del dia (columna hour del indice) que marca la PRIMERA barra de la sesion regular
}


def _media_diaria_regimen(df, n_tendencia):
    """
    Media movil de largo plazo sobre el cierre DIARIO, retrasada un dia completo
    para que en cualquier barra intradiaria del dia T solo se use informacion
    de cierres de dias ya terminados (T-1 y anteriores). No usa ninguna barra
    futura dentro del dia en curso: se apoya exclusivamente en la marca de
    tiempo propia de cada fila (su fecha de calendario), nunca en comparar
    contra filas vecinas.
    """
    cierre_diario = df["close"].resample("D").last()
    media_diaria = cierre_diario.rolling(window=n_tendencia, min_periods=n_tendencia).mean()
    # Se retrasa un dia: la media "de hoy" solo puede usar cierres hasta ayer.
    media_diaria_retrasada = media_diaria.shift(1)

    # Se proyecta sobre el indice intradiario por fecha de calendario, con
    # relleno hacia adelante (ffill) para los dias donde no hubo recalculo
    # (festivos, huecos de datos). ffill solo propaga valores YA conocidos
    # hacia el futuro, nunca al reves, por lo que no introduce fuga.
    media_por_fecha = media_diaria_retrasada.reindex(df.index.normalize())
    media_por_fecha = media_por_fecha.ffill()
    media_por_fecha.index = df.index
    return media_por_fecha


def indicators(df, n_tendencia, hora_entrada, hora_salida):
    media_regimen = _media_diaria_regimen(df, n_tendencia)
    ratio_regimen = df["close"] / media_regimen

    hora = pd.Series(df.index.hour, index=df.index).astype(float)

    es_barra_cierre = (hora == float(hora_entrada)).astype(float)
    es_barra_apertura = (hora == float(hora_salida)).astype(float)

    out = pd.DataFrame(
        {
            "media_diaria_regimen": media_regimen,
            "ratio_close_vs_media": ratio_regimen,
            "hora_del_dia": hora,
            "es_barra_cierre_sesion": es_barra_cierre,
            "es_barra_apertura_sesion": es_barra_apertura,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_tendencia, hora_entrada, hora_salida):
    ind = indicators(df, n_tendencia, hora_entrada, hora_salida)

    es_barra_cierre_sesion = ind["es_barra_cierre_sesion"] > 0.5
    es_barra_apertura_sesion = ind["es_barra_apertura_sesion"] > 0.5

    # Filtro de regimen: no cobrar la prima overnight si el activo esta por
    # debajo de su media de largo plazo (mercado bajista estructural), ya que
    # ahi el hueco overnight tiende a cambiar de signo. Usa solo informacion
    # ya conocida al cierre de la barra actual (media retrasada un dia).
    regimen_alcista = ind["ratio_close_vs_media"] > 1.0
    regimen_alcista = regimen_alcista.fillna(False)

    entries = es_barra_cierre_sesion & regimen_alcista
    exits = es_barra_apertura_sesion

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits