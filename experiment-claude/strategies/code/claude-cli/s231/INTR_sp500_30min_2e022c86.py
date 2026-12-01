import pandas as pd
import numpy as np
import math

# ------------------------------------------------------------------
# Estrategia: reequilibrio de fondos en el cierre del sp500 (30min)
#
# Tesis: los fondos indexados y ETFs apalancados deben comprar/vender
# una cantidad de acciones insensible al precio, concentrada en el
# último tramo fijo de la sesión de contado, para calzar su exposición
# contra el cierre oficial. Ese flujo mecánico es más intenso cuando la
# sesión viene en rojo (los apalancados largos deben restaurar
# exposición comprando). Se capta ese empuje comprando al abrir la
# última ventana_barras de la sesión, sólo en los días de la semana
# declarados como elegibles, y se liquida siempre en el cierre de la
# última barra de la sesión (sin overnight).
#
# IMPORTANTE sobre causalidad:
# - El cierre de la sesión de contado (16:00) es un dato de calendario
#   FIJO y conocido de antemano, no un parámetro buscado ni derivado de
#   los precios. Por eso "última barra de sesión" y "ventana de cierre"
#   se determinan comparando la HORA DEL RELOJ de cada barra contra esa
#   constante -- nunca contando cuántas barras tuvo la sesión completa
#   (eso sí sería mirar el futuro, porque no se sabe hasta que la
#   sesión termina si hubo un cierre anticipado).
# - El retorno acumulado de sesión usa como referencia la apertura de
#   la PRIMERA barra del día (conocida desde el primer instante de la
#   sesión) y el close de la barra actual (ya cerrada). Ninguno de los
#   dos requiere barras posteriores a la actual.
# ------------------------------------------------------------------

SESSION_CLOSE_MIN = 16 * 60      # 16:00, cierre de la sesión de contado (constante fija, no parámetro)
BAR_MINUTES = 30                 # timeframe de la estrategia

PARAM_SPACE = {
    "ventana_barras": (2, 8, "int"),        # nº de barras de 30min que forman la ventana de cierre
    "dia_semana_ini": (0, 4, "int"),        # día de la semana inicial elegible (0=lunes .. 4=viernes)
    "dia_semana_fin": (0, 4, "int"),        # día de la semana final elegible (inclusive)
    "umbral_ret": (-0.03, 0.03, "float"),   # umbral del retorno de sesión hasta la barra de entrada
}


def _bloques_causales(df, ventana_barras):
    """Construye, a partir únicamente del propio timestamp y de datos ya
    cerrados de la barra actual, los bloques causales que necesita la
    estrategia. No usa agregaciones sobre el futuro de la sesión."""
    idx = df.index

    # Minutos desde medianoche de cada barra: propiedad fija del timestamp,
    # conocida en el instante en que la barra se forma.
    minutos_dia = idx.hour * 60 + idx.minute

    # Día de la semana: propiedad de calendario fija, conocida de antemano.
    dia_semana = idx.dayofweek

    # Apertura de la sesión (primera barra del día). Se usa transform('first')
    # sobre la fecha del día: ese valor queda fijado desde la primera barra
    # y no cambia ni depende de barras posteriores del mismo día.
    fecha = idx.normalize()
    session_open = df.groupby(fecha)["open"].transform("first")

    # Retorno acumulado de la sesión hasta la barra actual (ya cerrada).
    # Usa sólo el close de la barra presente, nunca closes futuros.
    retorno_sesion = (df["close"] / session_open) - 1.0

    # Última barra de la sesión: la que abre a las (cierre - 30min), p.ej.
    # 15:30 si el cierre es 16:00. Es una comparación contra una constante
    # de calendario, no contra un máximo calculado sobre el día.
    ultima_barra_min = SESSION_CLOSE_MIN - BAR_MINUTES
    es_ultima_barra_sesion = (minutos_dia == ultima_barra_min)

    # Barra que abre la ventana de cierre: (cierre - ventana_barras*30min).
    inicio_ventana_min = SESSION_CLOSE_MIN - ventana_barras * BAR_MINUTES
    es_inicio_ventana_cierre = (minutos_dia == inicio_ventana_min)

    return retorno_sesion, pd.Series(dia_semana, index=idx), \
        pd.Series(es_inicio_ventana_cierre, index=idx), \
        pd.Series(es_ultima_barra_sesion, index=idx)


def indicators(df, ventana_barras, dia_semana_ini, dia_semana_fin, umbral_ret):
    retorno_sesion, dia_semana, es_inicio_ventana_cierre, es_ultima_barra_sesion = \
        _bloques_causales(df, ventana_barras)

    dia_lo = min(dia_semana_ini, dia_semana_fin)
    dia_hi = max(dia_semana_ini, dia_semana_fin)
    dia_valido = (dia_semana >= dia_lo) & (dia_semana <= dia_hi)

    out = pd.DataFrame(index=df.index)
    out["retorno_sesion"] = retorno_sesion
    out["dia_semana"] = dia_semana.astype(float)
    out["dia_valido"] = dia_valido.astype(float)
    out["es_inicio_ventana_cierre"] = es_inicio_ventana_cierre.astype(float)
    out["es_ultima_barra_sesion"] = es_ultima_barra_sesion.astype(float)
    out["umbral_ret"] = float(umbral_ret)
    return out


def generate_signals(df, ventana_barras, dia_semana_ini, dia_semana_fin, umbral_ret):
    ind = indicators(df, ventana_barras, dia_semana_ini, dia_semana_fin, umbral_ret)

    dia_valido = ind["dia_valido"] > 0.5
    es_inicio_ventana_cierre = ind["es_inicio_ventana_cierre"] > 0.5
    es_ultima_barra_sesion = ind["es_ultima_barra_sesion"] > 0.5
    retorno_bajo_umbral = ind["retorno_sesion"] <= umbral_ret

    entries = es_inicio_ventana_cierre & dia_valido & retorno_bajo_umbral
    exits = es_ultima_barra_sesion

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits