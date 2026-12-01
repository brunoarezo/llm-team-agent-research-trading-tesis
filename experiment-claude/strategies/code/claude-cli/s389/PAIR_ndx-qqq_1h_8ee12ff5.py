import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z_entrada": (1.0, 3.0, "float"),
    "umbral_z_salida": (0.1, 1.0, "float"),
    "max_barras": (5, 100, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, max_barras):
    idx_comun = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx_comun, "close"]
    close_b = df_b.loc[idx_comun, "close"]

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desv

    out = pd.DataFrame(index=idx_comun)
    out["close_a"] = close_a
    out["close_b"] = close_b
    out["spread"] = spread
    out["media_spread"] = media
    out["desv_spread"] = desv
    out["z"] = z

    return out


def generate_signals(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, max_barras):
    ind = indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, max_barras)
    idx = ind.index
    z = ind["z"]

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    posicion = 0  # 0 = sin posicion, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    z_vals = z.to_numpy()
    n = len(idx)

    for i in range(n):
        zi = z_vals[i]

        if posicion == 0:
            if np.isnan(zi):
                continue
            if zi <= -umbral_z_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif zi >= umbral_z_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            salir_por_cruce = (not np.isnan(zi)) and (abs(zi) <= umbral_z_salida)
            salir_por_tiempo = barras_en_posicion >= max_barras

            if salir_por_cruce or salir_por_tiempo:
                if posicion == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto