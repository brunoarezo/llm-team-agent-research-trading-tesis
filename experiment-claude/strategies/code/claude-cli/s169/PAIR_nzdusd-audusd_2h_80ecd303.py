import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (60, 200, "int"),
    "banda": (1.5, 3.0, "float"),
    "salida_z": (0.2, 0.8, "float"),
    "hold_max": (20, 100, "int"),
    "ventana_regimen": (100, 400, "int"),
}


def indicators(df_a, df_b, ventana, banda, salida_z, hold_max, ventana_regimen):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b

    media = spread.rolling(ventana, min_periods=ventana).mean()
    desviacion = spread.rolling(ventana, min_periods=ventana).std()

    z = (spread - media) / desviacion

    desv_mediana = desviacion.rolling(ventana_regimen, min_periods=ventana_regimen).median()
    regimen_activo = desviacion > desv_mediana

    df = pd.DataFrame(index=df_a.index)
    df["spread"] = spread
    df["media"] = media
    df["desviacion"] = desviacion
    df["z"] = z
    df["desv_mediana"] = desv_mediana
    df["regimen_activo"] = regimen_activo

    return df


def generate_signals(df_a, df_b, ventana, banda, salida_z, hold_max, ventana_regimen):
    df = indicators(df_a, df_b, ventana, banda, salida_z, hold_max, ventana_regimen)
    z = df["z"]
    regimen_activo = df["regimen_activo"]

    n = len(df)
    entradas_largo = pd.Series(False, index=df.index)
    salidas_largo = pd.Series(False, index=df.index)
    entradas_corto = pd.Series(False, index=df.index)
    salidas_corto = pd.Series(False, index=df.index)

    valido = z.notna() & regimen_activo

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    z_vals = z.values
    valido_vals = valido.values

    for i in range(n):
        zi = z_vals[i]
        vi = valido_vals[i]

        if posicion == 0:
            if vi and zi <= -banda:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif vi and zi >= banda:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if (not math.isnan(zi) and zi >= -salida_z) or barras_en_posicion >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if (not math.isnan(zi) and zi <= salida_z) or barras_en_posicion >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto