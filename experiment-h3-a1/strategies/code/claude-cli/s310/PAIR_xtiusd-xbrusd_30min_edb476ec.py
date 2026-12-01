import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_vol_pct": (0.5, 0.95, "float"),
    "max_barras": (5, 100, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_vol_pct, max_barras):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    ratio = log_a - log_b

    media_ratio = ratio.rolling(window=ventana, min_periods=ventana).mean()
    std_ratio = ratio.rolling(window=ventana, min_periods=ventana).std()

    z_score = (ratio - media_ratio) / std_ratio

    ret_a = log_a.diff()
    ret_b = log_b.diff()
    vol_conjunta = (ret_a.rolling(window=ventana, min_periods=ventana).std()
                    + ret_b.rolling(window=ventana, min_periods=ventana).std())

    vol_percentil = vol_conjunta.rolling(window=ventana, min_periods=ventana).quantile(umbral_vol_pct)

    out = pd.DataFrame(index=df_a.index)
    out["ratio"] = ratio
    out["media_ratio"] = media_ratio
    out["std_ratio"] = std_ratio
    out["z_score"] = z_score
    out["vol_conjunta"] = vol_conjunta
    out["vol_percentil"] = vol_percentil

    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_vol_pct, max_barras):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_vol_pct, max_barras)

    z = ind["z_score"]
    vol_ok = ind["vol_conjunta"] < ind["vol_percentil"]
    datos_validos = z.notna() & vol_ok.notna()

    spread_barato = (z < -umbral_z) & vol_ok & datos_validos
    spread_caro = (z > umbral_z) & vol_ok & datos_validos

    vuelta_a_media_largo = (z >= 0) & datos_validos
    vuelta_a_media_corto = (z <= 0) & datos_validos

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    idx = df_a.index
    for i in range(n):
        if posicion == 0:
            if spread_barato.iloc[i]:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif spread_caro.iloc[i]:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if vuelta_a_media_largo.iloc[i] or barras_en_posicion >= max_barras:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if vuelta_a_media_corto.iloc[i] or barras_en_posicion >= max_barras:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto