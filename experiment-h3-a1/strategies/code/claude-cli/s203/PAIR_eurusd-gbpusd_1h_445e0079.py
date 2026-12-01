import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 120, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.0, 1.5, "float"),
    "act_n": (10, 80, "int"),
    "hold_max": (10, 150, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, act_n, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    ratio = close_a / close_b
    media = ratio.rolling(ventana, min_periods=ventana).mean()
    desv = ratio.rolling(ventana, min_periods=ventana).std()
    z = (ratio - media) / desv

    vol_conjunto = df_a["volume"] + df_b["volume"]
    vol_mediana = vol_conjunto.rolling(act_n, min_periods=act_n).median()
    comprimido = vol_conjunto < vol_mediana

    out = pd.DataFrame(
        {
            "ratio": ratio,
            "media": media,
            "desv": desv,
            "z": z,
            "vol_conjunto": vol_conjunto,
            "vol_mediana": vol_mediana,
            "comprimido": comprimido,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, act_n, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida, act_n, hold_max)

    z = ind["z"]
    comprimido = ind["comprimido"].fillna(False)

    z_valido = z.notna()
    cond_largo = (z < -umbral_z) & comprimido & z_valido
    cond_corto = (z > umbral_z) & comprimido & z_valido

    cond_largo = cond_largo.to_numpy()
    cond_corto = cond_corto.to_numpy()
    z_arr = z.to_numpy()
    z_valido_arr = z_valido.to_numpy()

    n = len(df_a.index)
    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    estado = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        if estado == 0:
            if cond_largo[i]:
                entradas_largo[i] = True
                estado = 1
                barras_en_pos = 0
            elif cond_corto[i]:
                entradas_corto[i] = True
                estado = -1
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            salir_por_z = z_valido_arr[i] and (abs(z_arr[i]) < umbral_salida)
            salir_por_tiempo = barras_en_pos >= hold_max
            if salir_por_z or salir_por_tiempo:
                if estado == 1:
                    salidas_largo[i] = True
                else:
                    salidas_corto[i] = True
                estado = 0
                barras_en_pos = 0

    idx = df_a.index
    return (
        pd.Series(entradas_largo, index=idx),
        pd.Series(salidas_largo, index=idx),
        pd.Series(entradas_corto, index=idx),
        pd.Series(salidas_corto, index=idx),
    )