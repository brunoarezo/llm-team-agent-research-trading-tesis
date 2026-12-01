"""Indicadores en estilo escalar: la referencia de la que se transcribe el MQL5.

Fuente: decisions/0059.

POR QUÉ NO SE USAN LOS INDICADORES NATIVOS DE MQL5
    `iATR` e `iRSI` usan suavizado de Wilder. Las estrategias aprobadas usan
    media móvil simple sobre el True Range y `ewm(alpha=1/periodo)` sobre el
    RSI. No son la misma función y nunca van a coincidir barra a barra.

POR QUÉ ESTE MÓDULO ESTÁ EN PYTHON SI EL PORT ES EN MQL5
    Para poder verificarlo. Escritas con bucles y sin pandas —como en MQL5— se
    contrastan contra la expresión exacta de pandas que copian, y el `.mqh` pasa
    a ser una transliteración de algo ya comprobado.

    `TesisIndicadores.mqh` y este archivo tienen que decir lo mismo. Si uno
    cambia, el otro también.

LA TRAMPA DEL EWM
    `Series.ewm(alpha=a).mean()` usa `adjust=True` por defecto, que NO es la
    recursión habitual `y = a·x + (1−a)·y`. Es

        y_t = Σ (1−a)^i · x_{t−i}  /  Σ (1−a)^i

    y se calcula llevando numerador y denominador por separado. Portarlo como la
    recursión ingenua da valores distintos durante decenas de barras, y en un
    RSI(2) con umbral eso mueve las señales.

    Los NaN se saltan sin avanzar la ponderación: es el comportamiento de pandas
    con `ignore_na=False` cuando los NaN están al principio, que es el caso real
    —`diff()` deja uno—.
"""

from __future__ import annotations


NAN = float("nan")


def _es_nan(x: float) -> bool:
    return x != x


def rolling_mean(valores: list[float], periodo: int) -> list[float]:
    """`Series.rolling(window=periodo, min_periods=periodo).mean()`."""
    n = len(valores)
    salida = [NAN] * n
    for i in range(periodo - 1, n):
        suma = 0.0
        completo = True
        for j in range(i - periodo + 1, i + 1):
            if _es_nan(valores[j]):
                completo = False
                break
            suma += valores[j]
        if completo:
            salida[i] = suma / periodo
    return salida


def rolling_max(valores: list[float], periodo: int) -> list[float]:
    """`Series.rolling(window=periodo, min_periods=periodo).max()`."""
    return _rolling_extremo(valores, periodo, mayor=True)


def rolling_min(valores: list[float], periodo: int) -> list[float]:
    """`Series.rolling(window=periodo, min_periods=periodo).min()`."""
    return _rolling_extremo(valores, periodo, mayor=False)


def _rolling_extremo(valores: list[float], periodo: int, mayor: bool) -> list[float]:
    n = len(valores)
    salida = [NAN] * n
    for i in range(periodo - 1, n):
        extremo = NAN
        completo = True
        for j in range(i - periodo + 1, i + 1):
            v = valores[j]
            if _es_nan(v):
                completo = False
                break
            if _es_nan(extremo) or (v > extremo if mayor else v < extremo):
                extremo = v
        if completo:
            salida[i] = extremo
    return salida


def ewm_media(valores: list[float], alpha: float, min_periods: int = 0) -> list[float]:
    """`Series.ewm(alpha=alpha, min_periods=min_periods).mean()`, con adjust=True.

    Numerador y denominador se llevan por separado, que es lo que hace que esto
    no sea la recursión ingenua.
    """
    decaimiento = 1.0 - alpha
    numerador = 0.0
    denominador = 0.0
    vistos = 0
    salida: list[float] = []

    for x in valores:
        if _es_nan(x):
            # Un NaN inicial no arranca la media ni consume ponderación.
            salida.append(NAN)
            continue
        numerador = x + decaimiento * numerador
        denominador = 1.0 + decaimiento * denominador
        vistos += 1
        salida.append(numerador / denominador if vistos >= min_periods else NAN)
    return salida


def true_range(altos: list[float], bajos: list[float], cierres: list[float]) -> list[float]:
    """El máximo de las tres distancias. La primera barra no tiene cierre previo."""
    n = len(cierres)
    salida = [NAN] * n
    for i in range(n):
        rango = altos[i] - bajos[i]
        if i == 0:
            # `close.shift(1)` deja NaN, y max() con NaN en pandas lo ignora:
            # la primera barra vale high - low.
            salida[i] = rango
            continue
        previo = cierres[i - 1]
        salida[i] = max(rango, abs(altos[i] - previo), abs(bajos[i] - previo))
    return salida


def atr_simple(
    altos: list[float], bajos: list[float], cierres: list[float], periodo: int
) -> list[float]:
    """Media móvil SIMPLE del True Range. No es Wilder, no es `iATR`."""
    return rolling_mean(true_range(altos, bajos, cierres), periodo)


def rsi_ewm(cierres: list[float], periodo: int) -> list[float]:
    """El RSI de las estrategias aprobadas: `ewm(alpha=1/periodo)` sobre gain/loss."""
    n = len(cierres)
    ganancias = [NAN] * n
    perdidas = [NAN] * n
    for i in range(1, n):
        delta = cierres[i] - cierres[i - 1]
        ganancias[i] = delta if delta > 0 else 0.0
        perdidas[i] = -delta if delta < 0 else 0.0

    alpha = 1.0 / periodo
    media_ganancia = ewm_media(ganancias, alpha, min_periods=periodo)
    media_perdida = ewm_media(perdidas, alpha, min_periods=periodo)

    salida = [NAN] * n
    for i in range(n):
        g, p = media_ganancia[i], media_perdida[i]
        if _es_nan(g) or _es_nan(p):
            continue
        if p == 0.0:
            # rs infinito: pandas devuelve 100, no NaN.
            salida[i] = 100.0 if g > 0.0 else NAN
            continue
        rs = g / p
        salida[i] = 100.0 - (100.0 / (1.0 + rs))
    return salida


def desplazar(valores: list[float], barras: int = 1) -> list[float]:
    """`Series.shift(barras)`: el `.shift(1)` de los canales de Donchian."""
    if barras <= 0:
        raise ValueError("desplazar solo hacia el pasado; hacia el futuro es lookahead")
    return [NAN] * barras + valores[:-barras]


__all__ = [
    "atr_simple",
    "desplazar",
    "ewm_media",
    "rolling_max",
    "rolling_mean",
    "rolling_min",
    "rsi_ewm",
    "true_range",
]

