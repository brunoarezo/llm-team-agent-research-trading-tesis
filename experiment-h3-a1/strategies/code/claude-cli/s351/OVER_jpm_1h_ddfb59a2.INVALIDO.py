import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_cierre": (0.1, 0.6, "float"),
    "hora_cierre_sesion": (13, 16, "int"),
}


def indicators(df, umbral_cierre, hora_cierre_sesion):
    """
    Calcula, de forma estrictamente causal (solo con barras ya cerradas del
    día en curso), el rango intradía acumulado y la posición del cierre
    dentro de ese rango, además de los marcadores de primera/última barra
    de sesión.

    - high_dia / low_dia: máximo/mínimo acumulado del día, usando cummax/
      cummin dentro de cada grupo de fecha natural. Por construcción, en la
      barra t solo intervienen las barras del mismo día con índice <= t.
    - es_ultima_barra: se determina SOLO con la hora de la propia barra
      (hora_cierre_sesion), nunca comparando con la barra siguiente. Es un
      hecho de calendario/horario de sesión conocido de antemano, no un dato
      futuro de precio.
    - primera_barra_dia: compara la fecha de la barra actual con la de la
      barra ANTERIOR (shift hacia el pasado), por lo que es causal.
    """
    fechas = pd.Series(df.index.date, index=df.index)

    high_dia = df.groupby(fechas)["high"].cummax()
    low_dia = df.groupby(fechas)["low"].cummin()
    rango_dia = high_dia - low_dia

    rango_valido = rango_dia.replace(0.0, np.nan)
    posicion_cierre = (df["close"] - low_dia) / rango_valido

    es_ultima_barra = pd.Series(
        (df.index.hour == hora_cierre_sesion).astype(int), index=df.index
    )

    fecha_previa = fechas.shift(1)
    primera_barra_dia = (fechas != fecha_previa).astype(int)

    out = pd.DataFrame(
        {
            "high_dia": high_dia,
            "low_dia": low_dia,
            "rango_dia": rango_dia,
            "posicion_cierre": posicion_cierre,
            "es_ultima_barra": es_ultima_barra,
            "primera_barra_dia": primera_barra_dia,
            "umbral_cierre": umbral_cierre,
        },
        index=df.index,
    )
    return out


def generate_signals(df, umbral_cierre, hora_cierre_sesion):
    ind = indicators(df, umbral_cierre, hora_cierre_sesion)

    es_ultima_barra = ind["es_ultima_barra"] == 1
    cierre_debil = ind["posicion_cierre"] <= umbral_cierre
    rango_valido = ind["rango_dia"] > 0

    entries = (es_ultima_barra & cierre_debil & rango_valido).fillna(False)
    entries = entries.astype(bool)

    primera_barra_dia = ind["primera_barra_dia"] == 1
    # La salida se dispara en la primera barra de la sesión siguiente,
    # únicamente si la barra inmediatamente anterior (ya conocida) generó
    # una entrada: shift(1) mira hacia el pasado, nunca hacia el futuro.
    exits = (primera_barra_dia & entries.shift(1).fillna(False)).astype(bool)

    return entries, exits