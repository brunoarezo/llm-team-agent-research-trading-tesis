import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana_z": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "ventana_vol": (100, 300, "int"),
}


def _spread(df_a, df_b):
    return np.log(df_a["close"]) + np.log(df_b["close"])


def indicators(df_a, df_b, ventana_z, z_entrada, z_salida, ventana_vol):
    spread = _spread(df_a, df_b)

    media = spread.rolling(window=ventana_z, min_periods=ventana_z).mean()
    desv = spread.rolling(window=ventana_z, min_periods=ventana_z).std()

    z = (spread - media) / desv

    # Mediana móvil de la propia desviación estándar (histórica, sin mirar al futuro)
    desv_mediana = desv.rolling(window=ventana_vol, min_periods=ventana_vol).median()
    dislocado = desv > desv_mediana

    out = pd.DataFrame(
        {
            "spread": spread,
            "media_movil": media,
            "desv_est": desv,
            "z": z,
            "desv_mediana": desv_mediana,
            "dislocado": dislocado,
        },
        index=spread.index,
    )
    return out


def generate_signals(df_a, df_b, ventana_z, z_entrada, z_salida, ventana_vol):
    ind = indicators(df_a, df_b, ventana_z, z_entrada, z_salida, ventana_vol)
    z = ind["z"]
    dislocado = ind["dislocado"].fillna(False)

    valido = z.notna() & dislocado

    entradas_largo = valido & (z < -z_entrada)
    entradas_corto = valido & (z > z_entrada)

    salidas_largo = z.notna() & (z >= -z_salida)
    salidas_corto = z.notna() & (z <= z_salida)

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    # Garantizar exclusividad entre entrada largo y entrada corto
    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto