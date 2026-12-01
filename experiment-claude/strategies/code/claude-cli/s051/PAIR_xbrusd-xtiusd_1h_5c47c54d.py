import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "z_stop": (2.5, 5.0, "float"),
    "vol_max": (1.5, 4.0, "float"),
}


def indicators(df_a, df_b, ventana, umbral_z, z_salida, z_stop, vol_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b

    media = spread.rolling(ventana, min_periods=ventana).mean()
    desv = spread.rolling(ventana, min_periods=ventana).std()
    z = (spread - media) / desv

    # mediana de largo plazo de la desviación, calculada solo con datos pasados
    desv_mediana_larga = desv.expanding(min_periods=ventana).median()
    vol_ratio = desv / desv_mediana_larga
    estable = vol_ratio <= vol_max

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["desv_mediana_larga"] = desv_mediana_larga
    out["vol_ratio"] = vol_ratio
    out["estable"] = estable
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, z_salida, z_stop, vol_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, z_salida, z_stop, vol_max)
    z = ind["z"]
    estable = ind["estable"].fillna(False)

    z_valido = z.notna()

    entradas_largo = (z < -umbral_z) & estable & z_valido
    entradas_corto = (z > umbral_z) & estable & z_valido

    # las señales de entrada son mutuamente excluyentes por construcción
    # (z no puede ser simultáneamente < -umbral y > umbral)

    salidas_largo = (z > -z_salida) | (z < -z_stop)
    salidas_corto = (z < z_salida) | (z > z_stop)

    salidas_largo = salidas_largo & z_valido
    salidas_corto = salidas_corto & z_valido

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto