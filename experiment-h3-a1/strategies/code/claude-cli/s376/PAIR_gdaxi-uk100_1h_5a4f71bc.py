import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "hold_max": (5, 100, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    ratio = close_a / close_b
    media = ratio.rolling(window=ventana, min_periods=ventana).mean()
    std = ratio.rolling(window=ventana, min_periods=ventana).std()

    z = (ratio - media) / std
    z = z.shift(1)

    std_shift = std.shift(1)
    std_mediana = std_shift.rolling(window=250, min_periods=250).median()

    out = pd.DataFrame(index=ratio.index)
    out["ratio"] = ratio
    out["media"] = media
    out["std"] = std
    out["z"] = z
    out["std_shift"] = std_shift
    out["std_mediana_250"] = std_mediana
    out["dispersion_alta"] = std_shift > std_mediana

    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max)

    z = ind["z"]
    dispersion_alta = ind["dispersion_alta"].fillna(False)

    valid = z.notna()

    barato = valid & dispersion_alta & (z < -umbral_entrada)
    caro = valid & dispersion_alta & (z > umbral_entrada)

    index = df_a.index
    n = len(index)

    entradas_largo = pd.Series(False, index=index)
    salidas_largo = pd.Series(False, index=index)
    entradas_corto = pd.Series(False, index=index)
    salidas_corto = pd.Series(False, index=index)

    posicion = 0  # 0 = plana, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    z_vals = z.values
    barato_vals = barato.values
    caro_vals = caro.values

    for i in range(n):
        zi = z_vals[i]
        z_valido = not np.isnan(zi)

        if posicion == 0:
            if barato_vals[i]:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif caro_vals[i]:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            reversion = z_valido and (abs(zi) < umbral_salida)
            tiempo_agotado = barras_en_posicion >= hold_max
            if reversion or tiempo_agotado:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            reversion = z_valido and (abs(zi) < umbral_salida)
            tiempo_agotado = barras_en_posicion >= hold_max
            if reversion or tiempo_agotado:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto