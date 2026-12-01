import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.2, 1.2, "float"),
    "hold_max": (6, 60, "int"),
}


def _log_ratio_stats(df_a, df_b, ventana):
    log_ratio = np.log(df_a["close"]) - np.log(df_b["close"])
    media = log_ratio.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = log_ratio.rolling(window=ventana, min_periods=ventana).std()
    z = (log_ratio - media) / desviacion.replace(0.0, np.nan)
    desv_mediana = desviacion.rolling(window=200, min_periods=200).median()
    return log_ratio, media, desviacion, z, desv_mediana


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    log_ratio, media, desviacion, z, desv_mediana = _log_ratio_stats(df_a, df_b, ventana)

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["desviacion"] = desviacion
    out["z"] = z
    out["desv_mediana"] = desv_mediana
    out["filtro_amplitud"] = desviacion > desv_mediana
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    log_ratio, media, desviacion, z, desv_mediana = _log_ratio_stats(df_a, df_b, ventana)

    filtro_amplitud = desviacion > desv_mediana
    valido = z.notna() & desv_mediana.notna() & filtro_amplitud

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.values
    valido_vals = valido.values

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        ok = valido_vals[i]

        if posicion == 0:
            if ok:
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
            revertido = ok and abs(zi) < umbral_salida
            expirado = barras_en_pos >= hold_max

            if posicion == 1 and (revertido or expirado):
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
            elif posicion == -1 and (revertido or expirado):
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto