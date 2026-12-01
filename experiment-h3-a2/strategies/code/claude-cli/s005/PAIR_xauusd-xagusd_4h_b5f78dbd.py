import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "k": (2, 20, "int"),
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "h": (2, 40, "int"),
}


def _calc(df_a, df_b, k, ventana, umbral_z, h):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    ret_a = log_a - log_a.shift(k)
    ret_b = log_b - log_b.shift(k)

    d = ret_b - ret_a

    std_d = d.rolling(window=ventana, min_periods=ventana).std()

    z = d / std_d
    z = z.replace([np.inf, -np.inf], np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["d"] = d
    out["std_d"] = std_d
    out["z"] = z
    out["umbral_z"] = umbral_z
    return out


def indicators(df_a, df_b, k, ventana, umbral_z, h):
    out = _calc(df_a, df_b, k, ventana, umbral_z, h)
    return out


def generate_signals(df_a, df_b, k, ventana, umbral_z, h):
    ind = _calc(df_a, df_b, k, ventana, umbral_z, h)
    z = ind["z"]

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_prev = z.shift(1)

    # Entradas: d normalizado (z) por encima de +umbral => largo del spread
    #   (largo xauusd / corto xagusd)
    cond_largo = (z > umbral_z) & z.notna()
    # z por debajo de -umbral => corto del spread
    #   (largo xagusd / corto xauusd)
    cond_corto = (z < -umbral_z) & z.notna()

    entradas_largo = cond_largo
    entradas_corto = cond_corto & (~cond_largo)

    # Salidas por cruce de cero: z_prev y z tienen signos opuestos o z==0
    cruce_cero = ((z_prev > 0) & (z <= 0)) | ((z_prev < 0) & (z >= 0))
    cruce_cero = cruce_cero.fillna(False)

    # Seguimiento de barras desde la entrada para la salida por tiempo (H barras)
    z_vals = z.values
    cruce_vals = cruce_cero.values
    long_entry_vals = entradas_largo.values
    short_entry_vals = entradas_corto.values

    salida_largo_vals = np.zeros(n, dtype=bool)
    salida_corto_vals = np.zeros(n, dtype=bool)
    entrada_largo_final = np.zeros(n, dtype=bool)
    entrada_corto_final = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        salida_por_tiempo = False
        salida_por_cero = False

        if posicion != 0:
            barras_en_posicion += 1
            if cruce_vals[i]:
                salida_por_cero = True
            elif barras_en_posicion >= h:
                salida_por_tiempo = True

            if salida_por_cero or salida_por_tiempo:
                if posicion == 1:
                    salida_largo_vals[i] = True
                else:
                    salida_corto_vals[i] = True
                posicion = 0
                barras_en_posicion = 0

        if posicion == 0:
            if long_entry_vals[i]:
                entrada_largo_final[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif short_entry_vals[i]:
                entrada_corto_final[i] = True
                posicion = -1
                barras_en_posicion = 0

    entradas_largo = pd.Series(entrada_largo_final, index=idx)
    entradas_corto = pd.Series(entrada_corto_final, index=idx)
    salidas_largo = pd.Series(salida_largo_vals, index=idx)
    salidas_corto = pd.Series(salida_corto_vals, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto