import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida_z": (0.1, 1.0, "float"),
    "hold_max": (10, 200, "int"),
    "regimen_lookback_mult": (2, 8, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida_z, hold_max, regimen_lookback_mult):
    # df_a = eurusd, df_b = usdchf
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    # spread = log del eurchf sintetico (eurusd * usdchf)
    spread = log_a + log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desv

    # regimen: desviacion movil actual vs su mediana historica reciente
    regimen_lookback = ventana * regimen_lookback_mult
    desv_mediana = desv.rolling(window=regimen_lookback, min_periods=regimen_lookback).median()
    regimen_anclado = desv < desv_mediana

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["desv_mediana"] = desv_mediana
    out["regimen_anclado"] = regimen_anclado

    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida_z, hold_max, regimen_lookback_mult):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida_z, hold_max, regimen_lookback_mult)

    z = ind["z"]
    regimen_anclado = ind["regimen_anclado"]

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    valid = z.notna() & regimen_anclado.notna()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    z_vals = z.values
    regimen_vals = regimen_anclado.values
    valid_vals = valid.values

    for i in range(n):
        if not valid_vals[i]:
            # sin datos suficientes: no se puede evaluar señal en esta barra
            if posicion != 0:
                barras_en_posicion += 1
            continue

        zi = z_vals[i]
        reg = regimen_vals[i]

        if posicion == 0:
            if reg and zi < -umbral_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif reg and zi > umbral_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            if posicion == 1:
                if abs(zi) < umbral_salida_z or barras_en_posicion >= hold_max:
                    salidas_largo.iloc[i] = True
                    posicion = 0
                    barras_en_posicion = 0
            elif posicion == -1:
                if abs(zi) < umbral_salida_z or barras_en_posicion >= hold_max:
                    salidas_corto.iloc[i] = True
                    posicion = 0
                    barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto