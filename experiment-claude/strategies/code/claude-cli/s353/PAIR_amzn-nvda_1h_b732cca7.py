import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.5, "float"),
    "hold_max": (10, 200, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    s = np.log(close_a) - np.log(close_b)
    media_s = s.rolling(window=ventana, min_periods=ventana).mean()
    d = s - media_s
    sigma_d = d.rolling(window=ventana, min_periods=ventana).std()

    z = d / sigma_d

    out = pd.DataFrame(index=idx)
    out["s"] = s
    out["media_s"] = media_s
    out["d"] = d
    out["sigma_d"] = sigma_d
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max)
    idx = ind.index
    z = ind["z"]

    n = len(idx)
    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = z.values

    for i in range(n):
        zi = z_vals[i]
        valido = not np.isnan(zi)

        if posicion == 0:
            if valido and zi < -umbral_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif valido and zi > umbral_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            salir = False
            if valido and abs(zi) < umbral_salida:
                salir = True
            elif barras_en_pos >= hold_max:
                salir = True

            if salir:
                if posicion == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto