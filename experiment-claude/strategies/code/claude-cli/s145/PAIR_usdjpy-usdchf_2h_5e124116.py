import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z_entrada": (1.0, 3.0, "float"),
    "umbral_z_salida": (0.1, 1.0, "float"),
    "disp_min_pct": (10.0, 60.0, "float"),
    "hold_max": (10, 150, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, disp_min_pct, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desv

    # Percentil móvil de la desviación típica sobre 500 barras (o menos si no hay historia suficiente),
    # usando solo información pasada (sin centrar, sin mirar al futuro).
    ventana_disp = 500
    min_periods_disp = max(ventana * 2, 30)

    def _percentil_movil(serie_desv):
        out = np.full(len(serie_desv), np.nan)
        valores = serie_desv.values
        for i in range(len(valores)):
            if i + 1 < min_periods_disp:
                continue
            inicio = max(0, i + 1 - ventana_disp)
            ventana_valores = valores[inicio:i + 1]
            ventana_valida = ventana_valores[~np.isnan(ventana_valores)]
            if len(ventana_valida) < min_periods_disp:
                continue
            actual = valores[i]
            if np.isnan(actual):
                continue
            out[i] = (ventana_valida <= actual).sum() / len(ventana_valida) * 100.0
        return pd.Series(out, index=serie_desv.index)

    percentil_disp = _percentil_movil(desv)

    df = pd.DataFrame(index=df_a.index)
    df["spread"] = spread
    df["media_spread"] = media
    df["desv_spread"] = desv
    df["z"] = z
    df["percentil_disp"] = percentil_disp

    return df


def generate_signals(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, disp_min_pct, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, disp_min_pct, hold_max)

    z = ind["z"]
    percentil_disp = ind["percentil_disp"]

    n = len(z)
    idx = z.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.values
    disp_vals = percentil_disp.values

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]
        di = disp_vals[i]

        if math.isnan(zi) or math.isnan(di):
            continue

        dispersion_suficiente = di >= disp_min_pct

        if posicion == 0:
            if dispersion_suficiente and zi < -umbral_z_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif dispersion_suficiente and zi > umbral_z_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if abs(zi) < umbral_z_salida or barras_en_posicion >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if abs(zi) < umbral_z_salida or barras_en_posicion >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto