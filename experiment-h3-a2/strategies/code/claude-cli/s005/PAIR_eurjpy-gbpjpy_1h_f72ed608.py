import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "salida_barras": (10, 100, "int"),
    "umbral_corte": (3.0, 6.0, "float"),
}


def indicators(df_a, df_b, ventana, umbral_z, salida_barras, umbral_corte):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    s = log_a - log_b
    media = s.rolling(window=ventana, min_periods=ventana).mean()
    desv = s.rolling(window=ventana, min_periods=ventana).std()

    z = (s - media) / desv

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = s
    out["media"] = media
    out["desviacion"] = desv
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, salida_barras, umbral_corte):
    ind = indicators(df_a, df_b, ventana, umbral_z, salida_barras, umbral_corte)
    z = ind["z"]

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_prev = z.shift(1)

    # Señales crudas de entrada: z por debajo/encima del umbral, usando solo
    # información hasta la barra actual (sin desplazamientos hacia el futuro).
    cond_entra_largo = (z < -umbral_z) & z.notna()
    cond_entra_corto = (z > umbral_z) & z.notna()

    # Reversión a cero: cruce respecto a la barra anterior.
    cruce_a_cero_desde_abajo = (z_prev < 0) & (z >= 0)
    cruce_a_cero_desde_arriba = (z_prev > 0) & (z <= 0)

    corte_regimen = (z.abs() > umbral_corte) & z.notna()

    z_vals = z.values
    cruce_abajo_vals = cruce_a_cero_desde_abajo.values
    cruce_arriba_vals = cruce_a_cero_desde_arriba.values
    corte_vals = corte_regimen.values
    entra_largo_vals = cond_entra_largo.values
    entra_corto_vals = cond_entra_corto.values

    el = np.zeros(n, dtype=bool)
    sl = np.zeros(n, dtype=bool)
    ec = np.zeros(n, dtype=bool)
    sc = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = sin posicion, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        if posicion == 0:
            if entra_largo_vals[i]:
                el[i] = True
                posicion = 1
                barras_en_pos = 0
            elif entra_corto_vals[i]:
                ec[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            salir = cruce_abajo_vals[i] or (barras_en_pos >= salida_barras) or corte_vals[i]
            if salir:
                sl[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            salir = cruce_arriba_vals[i] or (barras_en_pos >= salida_barras) or corte_vals[i]
            if salir:
                sc[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(el, index=idx)
    salidas_largo = pd.Series(sl, index=idx)
    entradas_corto = pd.Series(ec, index=idx)
    salidas_corto = pd.Series(sc, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto