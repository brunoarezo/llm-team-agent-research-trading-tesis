import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_bajadas": (2, 6, "int"),
    "mult_rango": (0.5, 2.0, "float"),
    "hold_barras": (1, 5, "int"),
}


def _session_id(index):
    return pd.Series(index.date, index=index)


def indicators(df, n_bajadas, mult_rango, hold_barras):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sesion = _session_id(df.index)
    # posición de la barra dentro de la sesión (0 = primera barra del día)
    pos_en_sesion = sesion.groupby(sesion).cumcount()

    # rango relativo de cada barra
    rango_rel = (high - low) / close

    # media móvil del rango relativo de las últimas 50 barras (sin mirar la actual)
    media_rango_50 = rango_rel.rolling(window=50, min_periods=50).mean().shift(1)

    # cierres estrictamente descendentes en las últimas n_bajadas barras
    cierres_bajando = pd.Series(True, index=df.index)
    for i in range(1, n_bajadas):
        cierres_bajando &= close.shift(i - 1) < close.shift(i)

    # todas esas barras deben pertenecer a la misma sesión (ninguna cruza medianoche)
    misma_sesion = pd.Series(True, index=df.index)
    for i in range(1, n_bajadas):
        misma_sesion &= (sesion.shift(i - 1) == sesion.shift(i))
    # además la posición en sesión debe ser >= n_bajadas - 1 para que la secuencia
    # completa esté dentro de la sesión actual
    misma_sesion &= (pos_en_sesion >= (n_bajadas - 1))

    secuencia_bajista = cierres_bajando & misma_sesion

    # condición de rango ordenado (no pánico), usando la barra actual (cerrada)
    rango_ordenado = rango_rel <= (mult_rango * media_rango_50)

    # máximo de la barra previa a la secuencia de bajadas (referencia de reversión)
    # la barra previa a la secuencia es la que está n_bajadas posiciones atrás
    max_previo_secuencia = high.shift(n_bajadas)

    out = pd.DataFrame(index=df.index)
    out["rango_rel"] = rango_rel
    out["media_rango_50"] = media_rango_50
    out["secuencia_bajista"] = secuencia_bajista.astype(float)
    out["rango_ordenado"] = rango_ordenado.astype(float)
    out["pos_en_sesion"] = pos_en_sesion.astype(float)
    out["max_previo_secuencia"] = max_previo_secuencia
    return out


def generate_signals(df, n_bajadas, mult_rango, hold_barras):
    close = df["close"]
    ind = indicators(df, n_bajadas, mult_rango, hold_barras)

    sesion = _session_id(df.index)
    pos_en_sesion = ind["pos_en_sesion"]

    # tamaño de sesión conocido solo hasta la barra actual: contamos barras totales
    # de cada sesión usando SOLO información ya observada (transform con barras
    # pasadas y presentes, sin mirar el futuro de la sesión). Para identificar si
    # una barra es la última de la sesión sin usar datos futuros, comparamos la
    # fecha de la barra siguiente ya conocida en el momento de evaluar la condición
    # de entrada: como operamos con barras cerradas, al cierre de la barra actual
    # aún no sabemos si vendrá otra barra en la misma sesión. Para no usar futuro,
    # NO filtramos la entrada por "no ser la última barra de la sesión" mirando
    # hacia adelante; en su lugar, usamos una regla horaria fija: en 1h con sesión
    # regular de 7 barras (pos 0..6), evitamos entrar en la última posición
    # conocida de antemano por el calendario de mercado (pos_en_sesion == 6).
    no_es_ultima_de_sesion = pos_en_sesion < 6

    entradas = (
        ind["secuencia_bajista"].astype(bool)
        & ind["rango_ordenado"].astype(bool)
        & no_es_ultima_de_sesion
    )

    # Salida por reversión: el cierre supera el máximo previo a la secuencia
    reversion = close > ind["max_previo_secuencia"]

    # Salida forzosa en la última barra de la sesión conocida de antemano (pos==6)
    cierre_forzoso_sesion = pos_en_sesion >= 6

    n = len(df)
    entradas_arr = entradas.to_numpy()
    reversion_arr = reversion.to_numpy()
    forzoso_arr = cierre_forzoso_sesion.to_numpy()

    salidas_arr = np.zeros(n, dtype=bool)
    en_posicion = False
    barras_en_posicion = 0

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            salir = False
            if reversion_arr[i]:
                salir = True
            if barras_en_posicion >= hold_barras:
                salir = True
            if forzoso_arr[i]:
                salir = True
            if salir:
                salidas_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0
                continue

        if (not en_posicion) and entradas_arr[i]:
            en_posicion = True
            barras_en_posicion = 0

    entradas_final = entradas & ~pd.Series(False, index=df.index)
    salidas = pd.Series(salidas_arr, index=df.index)

    return entradas, salidas