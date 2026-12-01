import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 80, "int"),
    "z_entrada": (1.2, 2.6, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "z_stop": (2.8, 4.5, "float"),
    "n_hold": (8, 60, "int"),
}


def indicators(df_a, df_b, ventana, z_entrada, z_salida, z_stop, n_hold):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(ventana).mean()
    desv = spread.rolling(ventana).std()
    z = (spread - media) / desv

    hist_ventana = max(ventana * 5, ventana + 1)
    desv_percentil20 = desv.rolling(hist_ventana).quantile(0.20)
    desv_valida = desv >= desv_percentil20

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["desv_percentil20"] = desv_percentil20
    out["desv_valida"] = desv_valida
    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, z_stop, n_hold):
    ind = indicators(df_a, df_b, ventana, z_entrada, z_salida, z_stop, n_hold)
    z = ind["z"]
    desv_valida = ind["desv_valida"].fillna(False)

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_vals = z.to_numpy()
    valida_vals = desv_valida.to_numpy()

    posicion = 0  # 0 = plana, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]
        vi = valida_vals[i]

        if math.isnan(zi):
            barras_en_posicion += 1 if posicion != 0 else 0
            continue

        if posicion == 0:
            if vi and zi < -z_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif vi and zi > z_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if abs(zi) < z_salida or abs(zi) > z_stop or barras_en_posicion >= n_hold:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if abs(zi) < z_salida or abs(zi) > z_stop or barras_en_posicion >= n_hold:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto