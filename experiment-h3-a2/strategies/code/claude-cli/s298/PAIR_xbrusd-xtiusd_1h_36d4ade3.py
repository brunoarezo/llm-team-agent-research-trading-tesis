import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "hold_max": (5, 100, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    diff = df_a["close"] - df_b["close"]
    media = diff.rolling(window=ventana, min_periods=ventana).mean()
    std = diff.rolling(window=ventana, min_periods=ventana).std()
    z = (diff - media) / std

    std_mediana = std.rolling(window=200, min_periods=200).median()
    filtro_calidad = std > std_mediana

    out = pd.DataFrame(index=df_a.index)
    out["diff"] = diff
    out["media"] = media
    out["std"] = std
    out["z"] = z
    out["std_mediana"] = std_mediana
    out["filtro_calidad"] = filtro_calidad
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max)
    z = ind["z"]
    filtro = ind["filtro_calidad"].fillna(False)

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_valid = z.notna()

    posicion = 0  # 0: plana, 1: largo spread, -1: corto spread
    barras_en_posicion = 0

    z_vals = z.values
    filtro_vals = filtro.values
    z_valid_vals = z_valid.values

    for i in range(n):
        zi = z_vals[i]
        valido = z_valid_vals[i] and not np.isnan(zi)

        if posicion == 0:
            if valido and filtro_vals[i]:
                if zi <= -umbral_entrada:
                    entradas_largo.iloc[i] = True
                    posicion = 1
                    barras_en_posicion = 0
                elif zi >= umbral_entrada:
                    entradas_corto.iloc[i] = True
                    posicion = -1
                    barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            debe_salir = False
            if valido and abs(zi) <= umbral_salida:
                debe_salir = True
            elif barras_en_posicion >= hold_max:
                debe_salir = True

            if debe_salir:
                if posicion == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto