import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana_z": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "max_deriva": (0.0001, 0.01, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana_z, umbral_z, max_deriva, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    # residuo = log(eurusd) + log(usdchf) ~ log(eurchf) con el dolar cancelado
    residuo = log_a + log_b

    media = residuo.rolling(window=ventana_z, min_periods=ventana_z).mean()
    desviacion = residuo.rolling(window=ventana_z, min_periods=ventana_z).std()

    z_score = (residuo - media) / desviacion.replace(0.0, np.nan)

    # pendiente de la media movil del residuo, normalizada por ventana
    pendiente = (media - media.shift(ventana_z)) / ventana_z

    out = pd.DataFrame(index=df_a.index)
    out["residuo"] = residuo
    out["media"] = media
    out["desviacion"] = desviacion
    out["z_score"] = z_score
    out["pendiente"] = pendiente

    return out


def generate_signals(df_a, df_b, ventana_z, umbral_z, max_deriva, hold_max):
    ind = indicators(df_a, df_b, ventana_z, umbral_z, max_deriva, hold_max)

    z = ind["z_score"]
    pendiente = ind["pendiente"]

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_valid = z.notna() & pendiente.notna()

    # spread barato: z muy negativo y la pendiente de la media no cae con fuerza
    # (es decir, no acompaña la caida mas alla de max_deriva)
    cond_largo = z_valid & (z < -umbral_z) & (pendiente > -max_deriva)

    # spread caro: z muy positivo y la pendiente de la media no sube con fuerza
    cond_corto = z_valid & (z > umbral_z) & (pendiente < max_deriva)

    # cruce de cero para salidas
    z_prev = z.shift(1)
    cruce_cero_desde_abajo = z_valid & z_prev.notna() & (z_prev < 0) & (z >= 0)
    cruce_cero_desde_arriba = z_valid & z_prev.notna() & (z_prev > 0) & (z <= 0)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    cond_largo_arr = cond_largo.to_numpy()
    cond_corto_arr = cond_corto.to_numpy()
    cruce_abajo_arr = cruce_cero_desde_abajo.to_numpy()
    cruce_arriba_arr = cruce_cero_desde_arriba.to_numpy()

    e_largo = np.zeros(n, dtype=bool)
    s_largo = np.zeros(n, dtype=bool)
    e_corto = np.zeros(n, dtype=bool)
    s_corto = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_largo:
            barras_en_pos += 1
            salir = cruce_abajo_arr[i] or (barras_en_pos >= hold_max)
            if salir:
                s_largo[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            salir = cruce_arriba_arr[i] or (barras_en_pos >= hold_max)
            if salir:
                s_corto[i] = True
                en_corto = False
                barras_en_pos = 0

        if not en_largo and not en_corto:
            if cond_largo_arr[i]:
                e_largo[i] = True
                en_largo = True
                barras_en_pos = 0
            elif cond_corto_arr[i]:
                e_corto[i] = True
                en_corto = True
                barras_en_pos = 0

    entradas_largo = pd.Series(e_largo, index=idx)
    salidas_largo = pd.Series(s_largo, index=idx)
    entradas_corto = pd.Series(e_corto, index=idx)
    salidas_corto = pd.Series(s_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto