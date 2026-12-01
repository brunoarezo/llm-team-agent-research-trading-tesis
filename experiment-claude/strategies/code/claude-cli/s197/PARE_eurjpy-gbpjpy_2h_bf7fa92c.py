import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "vol_n": (10, 60, "int"),
    "z_in": (1.0, 3.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana, vol_n, z_in, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    s = np.log(close_a) - np.log(close_b)
    media = s.rolling(ventana, min_periods=ventana).mean()
    desv = s.rolling(ventana, min_periods=ventana).std()
    z = (s - media) / desv

    ret_b = close_b.pct_change()
    vol_b = ret_b.rolling(vol_n, min_periods=vol_n).std()
    vol_b_mediana = vol_b.rolling(250, min_periods=250).median()
    filtro_riesgo = vol_b > vol_b_mediana

    out = pd.DataFrame(index=df_a.index)
    out["s"] = s
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["vol_b"] = vol_b
    out["vol_b_mediana"] = vol_b_mediana
    out["filtro_riesgo"] = filtro_riesgo
    return out


def generate_signals(df_a, df_b, ventana, vol_n, z_in, hold_max):
    ind = indicators(df_a, df_b, ventana, vol_n, z_in, hold_max)
    z = ind["z"]
    filtro_riesgo = ind["filtro_riesgo"].fillna(False)

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_valid = z.notna()

    posicion = 0  # 0 = plana, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = z.values
    filtro_vals = filtro_riesgo.values
    valid_vals = z_valid.values

    for i in range(n):
        zi = z_vals[i]
        valido = valid_vals[i]
        filtro = filtro_vals[i]

        if posicion == 1:
            barras_en_pos += 1
            if (valido and zi >= 0.0) or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if (valido and zi <= 0.0) or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

        if posicion == 0 and valido and filtro:
            if zi < -z_in:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zi > z_in:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto