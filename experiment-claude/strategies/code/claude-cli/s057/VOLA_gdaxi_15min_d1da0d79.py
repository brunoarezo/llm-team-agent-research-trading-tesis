import numpy as np
import pandas as pd

PARAM_SPACE = {
    "barras_previas": (2, 16, "int"),       # nº de barras de 15min antes de la apertura para medir el rango R
    "ventana_atr": (5, 30, "int"),          # ventana del ATR de 15min usado como referencia de volatilidad
    "factor_compresion": (0.5, 5.0, "float"),  # umbral: amplitud(R) < factor_compresion * ATR
    "factor_objetivo": (0.5, 4.0, "float"),    # objetivo de beneficio = factor_objetivo * amplitud(R)
}

# Horario de la sesión de contado del DAX (XETRA), asumiendo que el índice
# del DataFrame ya está en la hora local del mercado.
_APERTURA_MIN = 9 * 60          # 09:00
_CIERRE_MIN = 17 * 60 + 30      # 17:30
_ULTIMA_BARRA_SESION_MIN = _CIERRE_MIN - 15  # última barra de 15min dentro de la sesión (17:15)


def _core(df, barras_previas, ventana_atr, factor_compresion, factor_objetivo):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    minutos = pd.Series(df.index.hour * 60 + df.index.minute, index=df.index)

    en_sesion = (minutos >= _APERTURA_MIN) & (minutos <= _ULTIMA_BARRA_SESION_MIN)
    primera_barra_sesion = minutos == _APERTURA_MIN
    barra_cierre_forzado = minutos == _ULTIMA_BARRA_SESION_MIN

    # ATR de 15min (True Range clásico), solo con información pasada.
    rango_verdadero = np.maximum(
        high - low,
        np.maximum((high - prev_close).abs(), (low - prev_close).abs()),
    )
    atr = rango_verdadero.rolling(ventana_atr, min_periods=ventana_atr).mean()

    # Rango pre-apertura: máximo/mínimo de las 'barras_previas' velas
    # estrictamente anteriores a la barra actual (shift(1) evita mirar la
    # propia barra de apertura). Se "congela" en la primera barra de la
    # sesión y se mantiene fijo (ffill) durante el resto del día.
    rango_alto_bruto = high.shift(1).rolling(barras_previas, min_periods=barras_previas).max()
    rango_bajo_bruto = low.shift(1).rolling(barras_previas, min_periods=barras_previas).min()
    atr_bruto_pre = atr.shift(1)

    rango_alto = rango_alto_bruto.where(primera_barra_sesion).ffill().where(en_sesion)
    rango_bajo = rango_bajo_bruto.where(primera_barra_sesion).ffill().where(en_sesion)
    atr_apertura = atr_bruto_pre.where(primera_barra_sesion).ffill().where(en_sesion)

    rango_amplitud = rango_alto - rango_bajo
    rango_medio = (rango_alto + rango_bajo) / 2.0
    precio_objetivo = rango_alto + factor_objetivo * rango_amplitud
    comprimido = rango_amplitud < (factor_compresion * atr_apertura)

    return {
        "en_sesion": en_sesion,
        "barra_cierre_forzado": barra_cierre_forzado,
        "rango_alto": rango_alto,
        "rango_bajo": rango_bajo,
        "rango_medio": rango_medio,
        "rango_amplitud": rango_amplitud,
        "atr": atr,
        "atr_apertura": atr_apertura,
        "precio_objetivo": precio_objetivo,
        "comprimido": comprimido,
        "prev_close": prev_close,
    }


def indicators(df, barras_previas, ventana_atr, factor_compresion, factor_objetivo):
    core = _core(df, barras_previas, ventana_atr, factor_compresion, factor_objetivo)

    out = pd.DataFrame(index=df.index)
    out["rango_alto"] = core["rango_alto"]
    out["rango_bajo"] = core["rango_bajo"]
    out["rango_medio"] = core["rango_medio"]
    out["rango_amplitud"] = core["rango_amplitud"]
    out["atr"] = core["atr"]
    out["atr_apertura"] = core["atr_apertura"]
    out["precio_objetivo"] = core["precio_objetivo"]
    out["comprimido"] = core["comprimido"].astype(float)
    out["en_sesion"] = core["en_sesion"].astype(float)
    return out


def generate_signals(df, barras_previas, ventana_atr, factor_compresion, factor_objetivo):
    core = _core(df, barras_previas, ventana_atr, factor_compresion, factor_objetivo)

    close = df["close"]
    high = df["high"]
    prev_close = core["prev_close"]

    en_sesion = core["en_sesion"]
    comprimido = core["comprimido"].fillna(False)
    rango_alto = core["rango_alto"]
    rango_medio = core["rango_medio"]
    precio_objetivo = core["precio_objetivo"]
    barra_cierre_forzado = core["barra_cierre_forzado"]

    # Ruptura al alza: la barra cruza por encima del máximo del rango
    # pre-apertura, habiendo estado antes en o por debajo de él.
    cruce_al_alza = (close > rango_alto) & (prev_close <= rango_alto)

    entries = (en_sesion & comprimido & cruce_al_alza).fillna(False).astype(bool)

    salida_por_medio = en_sesion & (close < rango_medio)
    salida_por_objetivo = en_sesion & (high >= precio_objetivo)
    salida_por_cierre = barra_cierre_forzado

    exits = (salida_por_medio | salida_por_objetivo | salida_por_cierre).fillna(False).astype(bool)

    return entries, exits