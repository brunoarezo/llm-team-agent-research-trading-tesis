import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana_z": (10, 60, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.5, "float"),
    "ventana_actividad": (10, 100, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana_z, umbral_entrada, umbral_salida, ventana_actividad, hold_max):
    # Alinear ambas patas por fecha común (barras cerradas de ambos instrumentos)
    idx = df_a.index.intersection(df_b.index)
    a = df_a.loc[idx]
    b = df_b.loc[idx]

    log_spread = np.log(a["close"]) - np.log(b["close"])
    media = log_spread.rolling(ventana_z).mean()
    desviacion = log_spread.rolling(ventana_z).std()
    z = (log_spread - media) / desviacion

    vol_a_mediana = a["volume"].rolling(ventana_actividad).median()
    vol_b_mediana = b["volume"].rolling(ventana_actividad).median()
    activo = (a["volume"] > vol_a_mediana) & (b["volume"] > vol_b_mediana)

    out = pd.DataFrame(index=idx)
    out["log_spread"] = log_spread
    out["media_spread"] = media
    out["desviacion_spread"] = desviacion
    out["z"] = z
    out["vol_a_mediana"] = vol_a_mediana
    out["vol_b_mediana"] = vol_b_mediana
    out["actividad_ok"] = activo.astype(float)
    out["umbral_entrada_sup"] = float(umbral_entrada)
    out["umbral_entrada_inf"] = -float(umbral_entrada)
    out["umbral_salida"] = float(umbral_salida)
    out["hold_max"] = float(hold_max)

    return out


def generate_signals(df_a, df_b, ventana_z, umbral_entrada, umbral_salida, ventana_actividad, hold_max):
    ind = indicators(df_a, df_b, ventana_z, umbral_entrada, umbral_salida, ventana_actividad, hold_max)
    idx = ind.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = ind["z"].values
    activo_vals = ind["actividad_ok"].values

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(len(idx)):
        zi = z_vals[i]
        ai = activo_vals[i]

        if np.isnan(zi):
            continue

        if posicion == 0:
            if ai >= 1.0 and zi < -umbral_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif ai >= 1.0 and zi > umbral_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            reversion_completa = abs(zi) < umbral_salida
            tiempo_agotado = barras_en_posicion >= hold_max

            if posicion == 1 and (reversion_completa or tiempo_agotado):
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
            elif posicion == -1 and (reversion_completa or tiempo_agotado):
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto