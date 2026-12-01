import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_entrada": (0, 4, "int"),   # weekday (0=lunes ... 4=viernes) cuyo cierre de día se exige débil
    "dia_salida": (0, 4, "int"),    # weekday (0=lunes ... 4=viernes) en el que se busca salir
    "hold_max": (24, 300, "int"),   # barras (horas) máximas en posición si no aparece el día de salida
}


def _bloques_causales(df):
    """
    Construye, de forma estrictamente causal, los bloques necesarios para
    detectar el cierre de cada día de negociación sin usar información futura.

    Clave: NO se puede saber que una barra es "la última del día" en el
    instante en que ocurre (eso exigiría conocer si existen barras futuras
    ese mismo día). Lo que SÍ se puede saber, de forma causal, es que una
    barra es la PRIMERA de un día nuevo (comparando su fecha con la fecha de
    la barra inmediatamente anterior, vía shift(1)). En ese preciso instante
    -la primera barra del día siguiente- ya queda confirmado, con datos ya
    pasados, cuál fue el cierre y el weekday del día que acaba de terminar
    (son, simplemente, el close y el weekday de la barra anterior).
    """
    idx = df.index
    fecha = pd.Series(idx.date, index=idx)
    weekday = pd.Series(idx.weekday.astype(float), index=idx)

    # Primera barra de cada día de negociación (causal: solo mira hacia atrás)
    fecha_prev = fecha.shift(1)
    nuevo_dia = (fecha != fecha_prev) | fecha_prev.isna()

    # Cierre y weekday del día que ACABA de terminar, disponibles ya en la
    # primera barra del día siguiente (son el close/weekday de la barra
    # anterior, es decir shift(1), nunca de una barra futura).
    cierre_dia_cerrado = df["close"].shift(1)
    weekday_dia_cerrado = weekday.shift(1)

    # Solo tienen significado en las barras "nuevo_dia"; en el resto, NaN.
    cierre_dia_cerrado = cierre_dia_cerrado.where(nuevo_dia)
    weekday_dia_cerrado = weekday_dia_cerrado.where(nuevo_dia)

    # Cierre del día de negociación ANTERIOR al que acaba de cerrar: es el
    # último valor "cierre_dia_cerrado" confirmado antes de esta actualización.
    # shift(1) + ffill: solo mira hacia atrás en el tiempo, nunca hacia
    # adelante (no hay bfill ni interpolate).
    cierre_dia_anterior = cierre_dia_cerrado.shift(1).ffill()

    return nuevo_dia, weekday_dia_cerrado, cierre_dia_cerrado, cierre_dia_anterior


def indicators(df, dia_entrada, dia_salida, hold_max):
    nuevo_dia, weekday_dia_cerrado, cierre_dia_cerrado, cierre_dia_anterior = _bloques_causales(df)

    out = pd.DataFrame(index=df.index)
    out["nuevo_dia"] = nuevo_dia.astype(float)
    out["weekday_dia_cerrado"] = weekday_dia_cerrado
    out["cierre_dia_cerrado"] = cierre_dia_cerrado
    out["cierre_dia_anterior"] = cierre_dia_anterior
    # Valor de referencia auxiliar (no usado para decidir, solo informativo):
    # diferencia entre el cierre del día recién cerrado y el del día previo.
    out["debilidad_arranque"] = cierre_dia_cerrado - cierre_dia_anterior
    return out


def generate_signals(df, dia_entrada, dia_salida, hold_max):
    nuevo_dia, weekday_dia_cerrado, cierre_dia_cerrado, cierre_dia_anterior = _bloques_causales(df)

    weekday_ok = (weekday_dia_cerrado == float(dia_entrada))
    debilidad_ok = (cierre_dia_cerrado < cierre_dia_anterior)

    # Disparador de entrada: se confirma en la primera barra del día
    # siguiente a aquel cuyo weekday es dia_entrada, una vez verificado
    # (con datos ya pasados) que ese día cerró por debajo del cierre del
    # día de negociación anterior.
    entrada_trigger = (nuevo_dia & weekday_ok & debilidad_ok).fillna(False)

    # Disparador de salida "calendario": se confirma en la primera barra
    # del día siguiente a aquel cuyo weekday es dia_salida.
    salida_dia_trigger = (nuevo_dia & (weekday_dia_cerrado == float(dia_salida))).fillna(False)

    entrada_trigger = entrada_trigger.to_numpy()
    salida_dia_trigger = salida_dia_trigger.to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    en_posicion = False
    barras_en_posicion = 0

    for i in range(n):
        if not en_posicion:
            if entrada_trigger[i]:
                entries[i] = True
                en_posicion = True
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            if salida_dia_trigger[i] or barras_en_posicion >= hold_max:
                exits[i] = True
                en_posicion = False
                barras_en_posicion = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits