import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (60, 240, "int"),
    "umbral_entrada": (0.5, 2.5, "float"),
    "hold_max": (10, 90, "int"),
}


def _log_ratio_stats(df_a, df_b, ventana):
    log_ratio = np.log(df_a["close"]) - np.log(df_b["close"])
    media = log_ratio.rolling(window=ventana, min_periods=ventana).mean()
    desv = log_ratio.rolling(window=ventana, min_periods=ventana).std()
    z = (log_ratio - media) / desv
    return log_ratio, media, desv, z


def indicators(df_a, df_b, ventana, umbral_entrada, hold_max):
    log_ratio, media, desv, z = _log_ratio_stats(df_a, df_b, ventana)
    banda_sup = media + umbral_entrada * desv
    banda_inf = media - umbral_entrada * desv

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["banda_sup"] = banda_sup
    out["banda_inf"] = banda_inf
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, hold_max):
    log_ratio, media, desv, z = _log_ratio_stats(df_a, df_b, ventana)
    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.values

    estado = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    barras_en_pos = 0

    for i in range(1, n):
        z_prev = z_vals[i - 1]
        z_now = z_vals[i]
        if np.isnan(z_prev) or np.isnan(z_now):
            continue

        if estado == 0:
            # ratio cierra por debajo de media - k*desv habiendo estado por
            # encima en la barra anterior -> spread barato -> largo el spread
            cruce_barato = (z_prev >= -umbral_entrada) and (z_now < -umbral_entrada)
            # caso simétrico: cruce hacia arriba de la banda superior -> caro
            cruce_caro = (z_prev <= umbral_entrada) and (z_now > umbral_entrada)

            if cruce_barato:
                entradas_largo.iloc[i] = True
                estado = 1
                barras_en_pos = 0
            elif cruce_caro:
                entradas_corto.iloc[i] = True
                estado = -1
                barras_en_pos = 0

        elif estado == 1:
            barras_en_pos += 1
            vuelta_media = (z_prev < 0) and (z_now >= 0)
            if vuelta_media or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                estado = 0
                barras_en_pos = 0

        elif estado == -1:
            barras_en_pos += 1
            vuelta_media = (z_prev > 0) and (z_now <= 0)
            if vuelta_media or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                estado = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto