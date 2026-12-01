import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "ventana_larga": (100, 500, "int"),
    "umbral_z_entrada": (1.0, 3.0, "float"),
    "umbral_z_salida": (0.1, 1.0, "float"),
    "min_vol_spread": (0.5, 1.5, "float"),
}


def indicators(df_a, df_b, ventana, ventana_larga, umbral_z_entrada, umbral_z_salida, min_vol_spread):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desv

    mediana_desv_larga = desv.rolling(window=ventana_larga, min_periods=ventana_larga).median()
    umbral_vol_min = min_vol_spread * mediana_desv_larga

    vol_suficiente = desv > umbral_vol_min

    out = pd.DataFrame(index=spread.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["mediana_desv_larga"] = mediana_desv_larga
    out["umbral_vol_min"] = umbral_vol_min
    out["vol_suficiente"] = vol_suficiente

    return out


def generate_signals(df_a, df_b, ventana, ventana_larga, umbral_z_entrada, umbral_z_salida, min_vol_spread):
    ind = indicators(df_a, df_b, ventana, ventana_larga, umbral_z_entrada, umbral_z_salida, min_vol_spread)

    z = ind["z"]
    vol_ok = ind["vol_suficiente"].fillna(False)

    z_valid = z.notna()

    entradas_largo = (z < -umbral_z_entrada) & vol_ok & z_valid
    entradas_corto = (z > umbral_z_entrada) & vol_ok & z_valid

    salidas_largo = (z >= -umbral_z_salida) & z_valid
    salidas_corto = (z <= umbral_z_salida) & z_valid

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto