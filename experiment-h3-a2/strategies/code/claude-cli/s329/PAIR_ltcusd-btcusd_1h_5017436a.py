import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "barras_max": (10, 80, "int"),
}


def _zscore(df_a, df_b, ventana):
    log_ratio = np.log(df_a["close"]) - np.log(df_b["close"])
    media = log_ratio.rolling(window=ventana, min_periods=ventana).mean()
    desvio = log_ratio.rolling(window=ventana, min_periods=ventana).std()
    z = (log_ratio - media) / desvio.replace(0, np.nan)
    return log_ratio, media, desvio, z


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, barras_max):
    log_ratio, media, desvio, z = _zscore(df_a, df_b, ventana)
    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["desvio"] = desvio
    out["zscore"] = z
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, barras_max):
    _, _, _, z = _zscore(df_a, df_b, ventana)

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = z.to_numpy()

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            barras_en_pos = barras_en_pos + 1 if posicion != 0 else 0
            continue

        if posicion == 0:
            if zi < -umbral_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zi > umbral_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            if posicion == 1:
                if abs(zi) < umbral_salida or barras_en_pos >= barras_max:
                    salidas_largo.iloc[i] = True
                    posicion = 0
                    barras_en_pos = 0
            elif posicion == -1:
                if abs(zi) < umbral_salida or barras_en_pos >= barras_max:
                    salidas_corto.iloc[i] = True
                    posicion = 0
                    barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto