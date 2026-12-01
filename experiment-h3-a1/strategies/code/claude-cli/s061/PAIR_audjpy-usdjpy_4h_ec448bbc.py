import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "vol_ventana": (5, 60, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.0, 1.5, "float"),
    "max_barras": (10, 100, "int"),
}


def _residuo(df_a, df_b, ventana, vol_ventana):
    log_ratio = np.log(df_a["close"]) - np.log(df_b["close"])
    media = log_ratio.rolling(ventana, min_periods=ventana).mean()
    retorno_ratio = log_ratio.diff()
    vol_realizada = retorno_ratio.rolling(vol_ventana, min_periods=vol_ventana).std()
    vol_realizada = vol_realizada.replace(0.0, np.nan)
    z_score = (log_ratio - media) / vol_realizada
    return log_ratio, media, vol_realizada, z_score


def indicators(df_a, df_b, ventana, vol_ventana, umbral_entrada, umbral_salida, max_barras):
    log_ratio, media, vol_realizada, z_score = _residuo(df_a, df_b, ventana, vol_ventana)

    df = pd.DataFrame(index=df_a.index)
    df["log_ratio"] = log_ratio
    df["media_movil"] = media
    df["vol_realizada"] = vol_realizada
    df["z_score"] = z_score
    df["umbral_entrada_sup"] = umbral_entrada
    df["umbral_entrada_inf"] = -umbral_entrada
    df["umbral_salida_sup"] = umbral_salida
    df["umbral_salida_inf"] = -umbral_salida
    return df


def generate_signals(df_a, df_b, ventana, vol_ventana, umbral_entrada, umbral_salida, max_barras):
    log_ratio, media, vol_realizada, z_score = _residuo(df_a, df_b, ventana, vol_ventana)

    n = len(z_score)
    entradas_largo = pd.Series(False, index=z_score.index)
    salidas_largo = pd.Series(False, index=z_score.index)
    entradas_corto = pd.Series(False, index=z_score.index)
    salidas_corto = pd.Series(False, index=z_score.index)

    z_valores = z_score.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        z = z_valores[i]

        if np.isnan(z):
            barras_en_posicion = barras_en_posicion + 1 if posicion != 0 else 0
            continue

        if posicion == 0:
            if z < -umbral_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif z > umbral_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if z > -umbral_salida or barras_en_posicion >= max_barras:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if z < umbral_salida or barras_en_posicion >= max_barras:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto