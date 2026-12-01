import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 120, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "hold_max": (4, 20, "int"),
}


def _log_ratio_stats(df_a, df_b, ventana):
    log_ratio = np.log(df_a["close"]) - np.log(df_b["close"])
    media = log_ratio.rolling(ventana).mean()
    desv = log_ratio.rolling(ventana).std()
    z = (log_ratio - media) / desv
    # desplazar una barra: solo usar información ya cerrada y conocida
    z_shift = z.shift(1)
    desv_shift = desv.shift(1)
    desv_mediana = desv_shift.rolling(250).median()
    return log_ratio, media, desv, z_shift, desv_shift, desv_mediana


def indicators(df_a, df_b, ventana, umbral_z, hold_max):
    log_ratio, media, desv, z_shift, desv_shift, desv_mediana = _log_ratio_stats(
        df_a, df_b, ventana
    )
    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["media_movil"] = media
    out["desv_tipica"] = desv
    out["z_score"] = z_shift
    out["desv_mediana_250"] = desv_mediana
    out["filtro_dispersion"] = desv_shift > desv_mediana
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, hold_max):
    _, _, _, z, desv_shift, desv_mediana = _log_ratio_stats(df_a, df_b, ventana)

    filtro_dispersion = desv_shift > desv_mediana

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.values
    filtro_vals = filtro_dispersion.values

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        fi = filtro_vals[i]
        valido = not np.isnan(zi) and bool(fi)

        if posicion == 1:
            barras_en_pos += 1
            cruzo_cero = (not np.isnan(zi)) and (zi >= 0)
            tiempo_agotado = barras_en_pos >= hold_max
            if cruzo_cero or tiempo_agotado:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            cruzo_cero = (not np.isnan(zi)) and (zi <= 0)
            tiempo_agotado = barras_en_pos >= hold_max
            if cruzo_cero or tiempo_agotado:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

        if posicion == 0 and valido:
            if zi < -umbral_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zi > umbral_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto