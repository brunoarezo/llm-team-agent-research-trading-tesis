import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_momentum": (10, 60, "int"),
    "percentil_entrada": (55.0, 85.0, "float"),
    "ventana_media_entrada": (20, 100, "int"),
    "ventana_media_salida": (8, 40, "int"),
    "max_barras_en_posicion": (10, 60, "int"),
}

# Ventana fija para el cálculo del percentil histórico del momentum del spread
# (no es un parámetro libre: no altera la forma de la señal, solo la referencia
# estadística contra la que se compara, tal como describe la idea original).
_VENTANA_PERCENTIL = 500


def _percentil_rank(x):
    # Percentil (0-1) del último valor de la ventana respecto al resto de la
    # propia ventana. Solo usa datos dentro de la ventana trailing -> causal.
    ultimo = x[-1]
    return np.mean(x < ultimo)


def indicators(df_a, df_b, ventana_momentum, percentil_entrada, ventana_media_entrada,
                ventana_media_salida, max_barras_en_posicion):
    close_a = df_a["close"]
    close_b = df_b["close"]

    # Spread = log(audusd) + log(usdcad) = log(AUD/CAD), ambas patas al 50%.
    spread = np.log(close_a) + np.log(close_b)

    momentum = spread - spread.shift(ventana_momentum)

    percentil_momentum = momentum.rolling(
        window=_VENTANA_PERCENTIL, min_periods=_VENTANA_PERCENTIL
    ).apply(_percentil_rank, raw=True)

    media_entrada = spread.rolling(window=ventana_media_entrada,
                                    min_periods=ventana_media_entrada).mean()
    media_salida = spread.rolling(window=ventana_media_salida,
                                   min_periods=ventana_media_salida).mean()

    df = pd.DataFrame({
        "spread": spread,
        "momentum": momentum,
        "percentil_momentum": percentil_momentum,
        "media_entrada": media_entrada,
        "media_salida": media_salida,
    }, index=spread.index)

    return df


def generate_signals(df_a, df_b, ventana_momentum, percentil_entrada, ventana_media_entrada,
                      ventana_media_salida, max_barras_en_posicion):
    ind = indicators(df_a, df_b, ventana_momentum, percentil_entrada, ventana_media_entrada,
                      ventana_media_salida, max_barras_en_posicion)

    spread = ind["spread"]
    media_entrada = ind["media_entrada"]
    media_salida = ind["media_salida"]
    percentil_momentum = ind["percentil_momentum"]

    umbral_alto = percentil_entrada / 100.0
    umbral_bajo = 1.0 - umbral_alto

    # Condiciones crudas de entrada (sin considerar el estado de la posición).
    cond_larga = (percentil_momentum > umbral_alto) & (spread > media_entrada)
    cond_corta = (percentil_momentum < umbral_bajo) & (spread < media_entrada)

    # Cruces del spread respecto a su media de salida (causales: comparan la
    # barra anterior con la actual, sin mirar al futuro).
    prev_spread = spread.shift(1)
    prev_media_salida = media_salida.shift(1)
    cruce_abajo = (prev_spread >= prev_media_salida) & (spread < media_salida)
    cruce_arriba = (prev_spread <= prev_media_salida) & (spread > media_salida)

    idx = spread.index
    n = len(idx)

    cond_larga_np = cond_larga.to_numpy()
    cond_corta_np = cond_corta.to_numpy()
    cruce_abajo_np = cruce_abajo.to_numpy()
    cruce_arriba_np = cruce_arriba.to_numpy()

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plana, 1 = larga del spread, -1 = corta del spread
    barras_en_pos = 0

    for i in range(n):
        raw_l = bool(cond_larga_np[i])
        raw_c = bool(cond_corta_np[i])

        sal_l = False
        sal_c = False

        if posicion == 1:
            barras_en_pos += 1
            # La salida natural, el límite temporal o una nueva confirmación
            # contraria cierran la posición en esta misma barra: así un giro
            # directo de largo a corto siempre se puede ejecutar.
            if cruce_abajo_np[i] or barras_en_pos >= max_barras_en_posicion or raw_c:
                sal_l = True
        elif posicion == -1:
            barras_en_pos += 1
            if cruce_arriba_np[i] or barras_en_pos >= max_barras_en_posicion or raw_l:
                sal_c = True

        if sal_l:
            salidas_largo[i] = True
            posicion = 0
            barras_en_pos = 0
        if sal_c:
            salidas_corto[i] = True
            posicion = 0
            barras_en_pos = 0

        if posicion == 0:
            if raw_l and not raw_c:
                entradas_largo[i] = True
                posicion = 1
                barras_en_pos = 0
            elif raw_c and not raw_l:
                entradas_corto[i] = True
                posicion = -1
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto