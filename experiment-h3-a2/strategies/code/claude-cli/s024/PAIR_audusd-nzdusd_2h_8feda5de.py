import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (60, 400, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.0, 1.5, "float"),
    "vol_ratio_max": (0.5, 1.5, "float"),
    "max_barras": (10, 120, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, vol_ratio_max, max_barras):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(ventana, min_periods=ventana).mean()
    std = spread.rolling(ventana, min_periods=ventana).std()
    z = (spread - media) / std

    std_mediana_2n = std.rolling(2 * ventana, min_periods=2 * ventana).median()
    vol_ratio = std / std_mediana_2n
    regimen_estable = vol_ratio < vol_ratio_max

    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "std": std,
            "z": z,
            "std_mediana_2n": std_mediana_2n,
            "vol_ratio": vol_ratio,
            "regimen_estable": regimen_estable,
        },
        index=spread.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, vol_ratio_max, max_barras):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, vol_ratio_max, max_barras)

    idx = ind.index
    z_vals = ind["z"].values
    reg_vals = ind["regimen_estable"].fillna(False).values

    n = len(idx)
    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    posicion = 0
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]
        regi = reg_vals[i]

        if np.isnan(zi):
            continue

        if posicion == 0:
            if regi and zi < -umbral_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif regi and zi > umbral_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if zi > -umbral_salida or barras_en_posicion >= max_barras:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if zi < umbral_salida or barras_en_posicion >= max_barras:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto