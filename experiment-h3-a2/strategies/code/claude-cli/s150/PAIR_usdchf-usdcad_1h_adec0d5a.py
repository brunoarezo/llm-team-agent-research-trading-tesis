import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 120, "int"),          # ventana corta para media/desv del spread (log usdchf - log usdcad)
    "umbral_z": (1.0, 3.0, "float"),      # umbral de entrada en desviaciones estandar
    "ventana_larga": (150, 500, "int"),   # ventana larga de referencia para la dispersion "normal" del residuo
    "pct_disp": (0.6, 1.4, "float"),      # tope: desv_corta/desv_larga debe estar por debajo de este ratio para entrar
    "H": (10, 80, "int"),                 # barras maximas en posicion antes de forzar salida
}


def indicators(df_a, df_b, ventana, umbral_z, ventana_larga, pct_disp, H):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = log_a - log_b
    media = spread.rolling(ventana, min_periods=ventana).mean()
    desv = spread.rolling(ventana, min_periods=ventana).std()
    z = (spread - media) / desv

    desv_larga = desv.rolling(ventana_larga, min_periods=ventana_larga).mean()
    ratio_disp = desv / desv_larga

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["desv_larga"] = desv_larga
    out["ratio_disp"] = ratio_disp
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, ventana_larga, pct_disp, H):
    ind = indicators(df_a, df_b, ventana, umbral_z, ventana_larga, pct_disp, H)

    z = ind["z"]
    ratio_disp = ind["ratio_disp"]

    filtro_disp = ratio_disp < pct_disp
    barato = (z < -umbral_z) & filtro_disp
    caro = (z > umbral_z) & filtro_disp
    cierre_z = z.abs() < 0.3

    n = len(ind)
    idx = ind.index

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    barato_v = barato.to_numpy()
    caro_v = caro.to_numpy()
    cierre_v = cierre_z.to_numpy()
    valid_v = z.notna().to_numpy() & ratio_disp.notna().to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        if not valid_v[i]:
            continue

        if posicion == 0:
            if barato_v[i]:
                entradas_largo[i] = True
                posicion = 1
                barras_en_pos = 0
            elif caro_v[i]:
                entradas_corto[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if cierre_v[i] or barras_en_pos >= H:
                salidas_largo[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if cierre_v[i] or barras_en_pos >= H:
                salidas_corto[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto