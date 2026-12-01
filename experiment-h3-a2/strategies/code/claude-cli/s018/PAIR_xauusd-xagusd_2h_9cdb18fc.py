import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_larga": (150, 500, "int"),
    "umbral_alto": (0.75, 0.95, "float"),
    "umbral_salida": (0.05, 0.20, "float"),
    "hold_max": (20, 150, "int"),
}


def _posicion_percentil(ratio, n_larga):
    roll_min = ratio.rolling(window=n_larga, min_periods=n_larga).min()
    roll_max = ratio.rolling(window=n_larga, min_periods=n_larga).max()
    rango = roll_max - roll_min
    pos = (ratio - roll_min) / rango.replace(0.0, np.nan)
    return pos, roll_min, roll_max


def indicators(df_a, df_b, n_larga, umbral_alto, umbral_salida, hold_max):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a["close"].reindex(idx)
    close_b = df_b["close"].reindex(idx)

    ratio = close_a / close_b
    pos, roll_min, roll_max = _posicion_percentil(ratio, n_larga)

    out = pd.DataFrame(index=idx)
    out["ratio"] = ratio
    out["roll_min"] = roll_min
    out["roll_max"] = roll_max
    out["pos"] = pos
    out["pos_prev"] = pos.shift(1)
    out["umbral_bajo"] = 1.0 - umbral_alto
    out["dist_centro"] = (pos - 0.5).abs()
    return out


def generate_signals(df_a, df_b, n_larga, umbral_alto, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, n_larga, umbral_alto, umbral_salida, hold_max)

    pos = ind["pos"]
    pos_prev = ind["pos_prev"]
    umbral_bajo = 1.0 - umbral_alto

    valido = pos.notna() & pos_prev.notna()

    # Spread CARO (oro caro vs plata): pos cruza hacia arriba el umbral_alto -> vender A(xau) comprar B(xag) => "corto" spread
    cruce_arriba = valido & (pos > umbral_alto) & (pos_prev <= umbral_alto)
    # Spread BARATO (oro barato vs plata): pos cruza hacia abajo el umbral_bajo -> comprar A(xau) vender B(xag) => "largo" spread
    cruce_abajo = valido & (pos < umbral_bajo) & (pos_prev >= umbral_bajo)

    entradas_largo = cruce_abajo
    entradas_corto = cruce_arriba

    salidas_centro = valido & (ind["dist_centro"] < umbral_salida)

    salidas_largo = salidas_centro.copy()
    salidas_corto = salidas_centro.copy()

    # Salida forzada por tiempo: se cuenta la duración desde la última entrada válida,
    # usando solo información pasada (sin mirar al futuro).
    n = len(pos)
    barras_desde_entrada_largo = np.full(n, np.nan)
    barras_desde_entrada_corto = np.full(n, np.nan)

    en_largo = False
    en_corto = False
    contador_largo = 0
    contador_corto = 0

    entradas_largo_arr = entradas_largo.to_numpy()
    entradas_corto_arr = entradas_corto.to_numpy()
    salidas_centro_arr = salidas_centro.to_numpy()

    forzar_largo = np.zeros(n, dtype=bool)
    forzar_corto = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_largo:
            contador_largo += 1
            if salidas_centro_arr[i] or contador_largo >= hold_max:
                if not salidas_centro_arr[i] and contador_largo >= hold_max:
                    forzar_largo[i] = True
                en_largo = False
                contador_largo = 0

        if en_corto:
            contador_corto += 1
            if salidas_centro_arr[i] or contador_corto >= hold_max:
                if not salidas_centro_arr[i] and contador_corto >= hold_max:
                    forzar_corto[i] = True
                en_corto = False
                contador_corto = 0

        if entradas_largo_arr[i] and not en_largo:
            en_largo = True
            contador_largo = 0
        if entradas_corto_arr[i] and not en_corto:
            en_corto = True
            contador_corto = 0

    forzar_largo_s = pd.Series(forzar_largo, index=pos.index)
    forzar_corto_s = pd.Series(forzar_corto, index=pos.index)

    salidas_largo = salidas_largo | forzar_largo_s
    salidas_corto = salidas_corto | forzar_corto_s

    # Exclusividad estricta: si ambas entradas coincidieran en la misma barra (no debería,
    # dado que umbral_alto > umbral_bajo), se descartan ambas por seguridad.
    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    entradas_largo = entradas_largo.fillna(False).astype(bool)
    salidas_largo = salidas_largo.fillna(False).astype(bool)
    entradas_corto = entradas_corto.fillna(False).astype(bool)
    salidas_corto = salidas_corto.fillna(False).astype(bool)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto