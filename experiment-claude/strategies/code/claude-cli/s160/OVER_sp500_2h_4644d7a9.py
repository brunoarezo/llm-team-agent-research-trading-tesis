import numpy as np
import pandas as pd

# Hora (en la zona horaria del índice de datos) en la que EMPIEZA la última
# barra de 2h de la sesión de contado americana. Con barras de 2h alineadas
# a horas pares y sesión de contado ~9:30-16:00 hora de mercado, la barra
# 14:00-16:00 es la que cierra justo con el cierre de contado. Es una
# constante estructural del calendario bursátil (no un parámetro libre de
# la estrategia): se conoce de antemano, no se deduce mirando barras
# futuras, así que usarla no introduce look-ahead.
HORA_INICIO_ULTIMA_BARRA_SESION = 14

PARAM_SPACE = {
    "ratio_rango": (0.3, 1.2, "float"),
    "lookback_rango": (5, 40, "int"),
    "hold_bars": (1, 6, "int"),
}


def _bloques_core(df, lookback_rango):
    """Calcula, de forma causal, la marca de última barra de sesión y el
    rango intradía acumulado hasta esa barra (incluida)."""
    idx = df.index
    fecha = idx.normalize()

    # Última barra de la sesión de contado: identificada solo por su propia
    # hora de inicio, sin mirar ninguna barra posterior.
    es_ultima_barra_sesion = (idx.hour == HORA_INICIO_ULTIMA_BARRA_SESION)
    es_ultima_barra_sesion = pd.Series(es_ultima_barra_sesion, index=idx)

    # Rango acumulado desde el inicio del día de contado hasta la barra
    # actual (incluida). Al llegar a la última barra de la sesión, este
    # valor coincide con el rango verdadero de toda la sesión ya cerrada.
    grp = df.groupby(fecha)
    max_acum = grp["high"].cummax()
    min_acum = grp["low"].cummin()
    rango_dia = (max_acum - min_acum)
    rango_dia.index = idx

    # Serie dispersa: solo tiene valor en las barras de cierre de sesión.
    rango_sesion = rango_dia.where(es_ultima_barra_sesion)
    rango_sesion_denso = rango_sesion.dropna()

    # Media del rango de las `lookback_rango` sesiones PREVIAS (se excluye
    # la sesión actual con shift(1), que mira hacia atrás, no hacia
    # adelante).
    media_previa_densa = (
        rango_sesion_denso.shift(1)
        .rolling(lookback_rango, min_periods=lookback_rango)
        .mean()
    )
    media_previa = media_previa_densa.reindex(idx)

    return es_ultima_barra_sesion, rango_dia, media_previa


def indicators(df, ratio_rango, lookback_rango, hold_bars):
    es_ultima_barra_sesion, rango_dia, media_previa = _bloques_core(df, lookback_rango)

    ratio_observado = rango_dia / media_previa

    out = pd.DataFrame(index=df.index)
    out["es_cierre_sesion"] = es_ultima_barra_sesion.astype(float)
    out["rango_sesion_actual"] = rango_dia
    out["rango_sesion_medio_prev"] = media_previa
    out["ratio_rango_observado"] = ratio_observado
    out["umbral_ratio_rango"] = ratio_rango
    out["hold_bars"] = hold_bars
    return out


def generate_signals(df, ratio_rango, lookback_rango, hold_bars):
    es_ultima_barra_sesion, rango_dia, media_previa = _bloques_core(df, lookback_rango)

    condicion_contraccion = (rango_dia < ratio_rango * media_previa) & media_previa.notna()

    entradas = (es_ultima_barra_sesion & condicion_contraccion).fillna(False)
    entradas = entradas.astype(bool)

    salidas = entradas.shift(hold_bars, fill_value=False).astype(bool)

    return entradas, salidas