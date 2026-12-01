import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "max_barras": (5, 100, "int"),
    "ventana_filtro": (20, 200, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, max_barras, ventana_filtro):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    sigma = spread.rolling(window=ventana, min_periods=ventana).std()
    z = (spread - media) / sigma

    sigma_mediana = sigma.rolling(window=ventana_filtro, min_periods=ventana_filtro).median()
    filtro_vol = sigma > sigma_mediana

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["sigma"] = sigma
    out["z"] = z
    out["sigma_mediana"] = sigma_mediana
    out["filtro_vol"] = filtro_vol
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, max_barras, ventana_filtro):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, max_barras, ventana_filtro)

    z_valid = ind["z"].notna()
    filtro_vol = ind["filtro_vol"].fillna(False)

    cond_entrada_largo = (z_valid & filtro_vol & (ind["z"] < -umbral_entrada)).to_numpy(copy=True)
    cond_entrada_corto = (z_valid & filtro_vol & (ind["z"] > umbral_entrada)).to_numpy(copy=True)
    cond_salida_largo = (z_valid & (ind["z"] >= -umbral_salida)).to_numpy(copy=True)
    cond_salida_corto = (z_valid & (ind["z"] <= umbral_salida)).to_numpy(copy=True)

    n = len(df_a.index)
    out_entradas_largo = np.zeros(n, dtype=bool)
    out_salidas_largo = np.zeros(n, dtype=bool)
    out_entradas_corto = np.zeros(n, dtype=bool)
    out_salidas_corto = np.zeros(n, dtype=bool)

    posicion = 0
    barras_en_pos = 0

    for i in range(n):
        if posicion == 0:
            if cond_entrada_largo[i]:
                posicion = 1
                barras_en_pos = 0
                out_entradas_largo[i] = True
            elif cond_entrada_corto[i]:
                posicion = -1
                barras_en_pos = 0
                out_entradas_corto[i] = True
        elif posicion == 1:
            barras_en_pos += 1
            if cond_salida_largo[i] or barras_en_pos >= max_barras:
                out_salidas_largo[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if cond_salida_corto[i] or barras_en_pos >= max_barras:
                out_salidas_corto[i] = True
                posicion = 0
                barras_en_pos = 0

    index = df_a.index
    entradas_largo = pd.Series(out_entradas_largo, index=index)
    salidas_largo = pd.Series(out_salidas_largo, index=index)
    entradas_corto = pd.Series(out_entradas_corto, index=index)
    salidas_corto = pd.Series(out_salidas_corto, index=index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto