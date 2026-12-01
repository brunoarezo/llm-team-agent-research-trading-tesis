import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "hold_max": (10, 120, "int"),
    "vol_floor": (0.3, 1.2, "float"),
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max, vol_floor):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desv

    desv_mediana = desv.expanding(min_periods=ventana).median()
    vol_activa = desv > (vol_floor * desv_mediana)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["desv_mediana"] = desv_mediana
    out["vol_activa"] = vol_activa

    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max, vol_floor):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max, vol_floor)
    z = ind["z"]
    vol_activa = ind["vol_activa"].fillna(False)

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = z.to_numpy()
    vol_vals = vol_activa.to_numpy()

    for i in range(n):
        zi = z_vals[i]
        vi = vol_vals[i]

        if math.isnan(zi):
            continue

        if posicion == 0:
            if vi and zi < -umbral_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif vi and zi > umbral_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            salir_por_tiempo = barras_en_pos >= hold_max

            if posicion == 1:
                salir_por_reversion = abs(zi) < umbral_salida
                if salir_por_reversion or salir_por_tiempo:
                    salidas_largo.iloc[i] = True
                    posicion = 0
                    barras_en_pos = 0
            elif posicion == -1:
                salir_por_reversion = abs(zi) < umbral_salida
                if salir_por_reversion or salir_por_tiempo:
                    salidas_corto.iloc[i] = True
                    posicion = 0
                    barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto