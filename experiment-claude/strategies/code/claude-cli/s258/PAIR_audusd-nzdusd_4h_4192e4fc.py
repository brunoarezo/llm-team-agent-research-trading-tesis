import pandas as pd
import numpy as np

# Tamaño de pip del cruce implícito AUDNZD (audusd/nzdusd), cotizado a 4 decimales.
_PIP_AUDNZD = 0.0001

PARAM_SPACE = {
    "ventana": (10, 120, "int"),           # lookback en barras de 4h para media/desv. del spread
    "z_entrada": (1.0, 3.0, "float"),       # umbral de z-score para abrir posición
    "z_salida": (0.1, 1.0, "float"),        # umbral de z-score para cerrar posición
    "amplitud_min_pips": (5.0, 100.0, "float"),  # distancia mínima (en pips del audnzd implícito) para operar
    "hold_max": (10, 120, "int"),           # nº máximo de barras en posición antes de forzar salida
}


def indicators(df_a, df_b, ventana, z_entrada, z_salida, amplitud_min_pips, hold_max):
    idx = df_a.index.intersection(df_b.index)
    a_close = df_a.loc[idx, "close"]
    b_close = df_b.loc[idx, "close"]

    log_spread = np.log(a_close) - np.log(b_close)
    media = log_spread.rolling(window=ventana, min_periods=ventana).mean()
    sigma = log_spread.rolling(window=ventana, min_periods=ventana).std(ddof=0)
    z = (log_spread - media) / sigma

    # Cruce implícito AUDNZD ~ audusd/nzdusd, usado solo para expresar la distancia en pips.
    ratio_audnzd = a_close / b_close
    dist_precio = ratio_audnzd * (log_spread - media)
    amplitud_pips = dist_precio.abs() / _PIP_AUDNZD

    out = pd.DataFrame(index=idx)
    out["log_spread"] = log_spread
    out["media"] = media
    out["sigma"] = sigma
    out["z"] = z
    out["ratio_audnzd"] = ratio_audnzd
    out["amplitud_pips"] = amplitud_pips
    out["banda_entrada_sup"] = float(z_entrada)
    out["banda_entrada_inf"] = -float(z_entrada)
    out["banda_salida_sup"] = float(z_salida)
    out["banda_salida_inf"] = -float(z_salida)
    out["umbral_amplitud_pips"] = float(amplitud_min_pips)
    out["hold_max_barras"] = float(hold_max)
    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, amplitud_min_pips, hold_max):
    ind = indicators(df_a, df_b, ventana, z_entrada, z_salida, amplitud_min_pips, hold_max)
    idx = ind.index
    n = len(idx)

    z_vals = ind["z"].values
    amp_vals = ind["amplitud_pips"].values

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    estado = 0  # 0 = plano, 1 = largo spread (compra A, vende B), -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        ai = amp_vals[i]

        if np.isnan(zi) or np.isnan(ai):
            continue

        if estado == 0:
            if zi < -z_entrada and ai > amplitud_min_pips:
                entradas_largo[i] = True
                estado = 1
                barras_en_pos = 0
            elif zi > z_entrada and ai > amplitud_min_pips:
                entradas_corto[i] = True
                estado = -1
                barras_en_pos = 0

        elif estado == 1:
            barras_en_pos += 1
            if zi > -z_salida or barras_en_pos >= hold_max:
                salidas_largo[i] = True
                estado = 0
                barras_en_pos = 0

        elif estado == -1:
            barras_en_pos += 1
            if zi < z_salida or barras_en_pos >= hold_max:
                salidas_corto[i] = True
                estado = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=idx, name="entradas_largo")
    salidas_largo = pd.Series(salidas_largo, index=idx, name="salidas_largo")
    entradas_corto = pd.Series(entradas_corto, index=idx, name="entradas_corto")
    salidas_corto = pd.Series(salidas_corto, index=idx, name="salidas_corto")

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto