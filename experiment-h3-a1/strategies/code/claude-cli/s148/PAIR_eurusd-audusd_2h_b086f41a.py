import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z_entrada": (1.0, 3.0, "float"),
    "umbral_z_salida": (0.1, 1.0, "float"),
    "percentil_disp": (50.0, 90.0, "float"),
    "hold_max": (10, 200, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, percentil_disp, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desv

    ventana_larga = ventana * 4
    percentil_umbral = desv.rolling(window=ventana_larga, min_periods=ventana_larga).quantile(
        percentil_disp / 100.0
    )

    dispersion_contenida = desv < percentil_umbral

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["percentil_umbral"] = percentil_umbral
    out["dispersion_contenida"] = dispersion_contenida

    return out


def generate_signals(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, percentil_disp, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, percentil_disp, hold_max)

    z = ind["z"]
    dispersion_ok = ind["dispersion_contenida"].fillna(False)

    valido = z.notna() & ind["percentil_umbral"].notna()

    entradas_largo = (z <= -umbral_z_entrada) & dispersion_ok & valido
    entradas_corto = (z >= umbral_z_entrada) & dispersion_ok & valido

    # Aseguramos exclusividad estricta entre entradas
    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    salidas_reversion = (z.abs() <= umbral_z_salida) & valido

    n = len(df_a)
    entradas_largo_arr = entradas_largo.to_numpy()
    entradas_corto_arr = entradas_corto.to_numpy()
    salidas_reversion_arr = salidas_reversion.to_numpy()

    salidas_largo = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        if posicion == 1:
            barras_en_posicion += 1
            if salidas_reversion_arr[i] or barras_en_posicion >= hold_max:
                salidas_largo[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if salidas_reversion_arr[i] or barras_en_posicion >= hold_max:
                salidas_corto[i] = True
                posicion = 0
                barras_en_posicion = 0

        if posicion == 0:
            if entradas_largo_arr[i]:
                posicion = 1
                barras_en_posicion = 0
            elif entradas_corto_arr[i]:
                posicion = -1
                barras_en_posicion = 0

    # Si ya había posición abierta, no permitir nueva entrada en la misma barra
    entradas_largo_final = entradas_largo_arr.copy()
    entradas_corto_final = entradas_corto_arr.copy()

    posicion = 0
    for i in range(n):
        if posicion != 0:
            entradas_largo_final[i] = False
            entradas_corto_final[i] = False
            if salidas_largo[i] or salidas_corto[i]:
                posicion = 0
        else:
            if entradas_largo_final[i]:
                posicion = 1
            elif entradas_corto_final[i]:
                posicion = -1

    entradas_largo_out = pd.Series(entradas_largo_final, index=df_a.index)
    salidas_largo_out = pd.Series(salidas_largo, index=df_a.index)
    entradas_corto_out = pd.Series(entradas_corto_final, index=df_a.index)
    salidas_corto_out = pd.Series(salidas_corto, index=df_a.index)

    return entradas_largo_out, salidas_largo_out, entradas_corto_out, salidas_corto_out