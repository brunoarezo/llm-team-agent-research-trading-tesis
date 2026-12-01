import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "hold_max": (10, 120, "int"),
    "min_disp_pct": (0.1, 0.6, "float"),
}


def _compute_core(df_a, df_b, ventana):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desv.replace(0.0, np.nan)

    # percentil histórico expansivo (solo con datos hasta la barra actual)
    # de la propia desviación, para el filtro de amplitud
    disp_rank = desv.expanding(min_periods=ventana).rank(pct=True)

    return spread, media, desv, z, disp_rank


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max, min_disp_pct):
    spread, media, desv, z, disp_rank = _compute_core(df_a, df_b, ventana)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["disp_rank"] = disp_rank
    out["umbral_z"] = umbral_z
    out["umbral_salida"] = umbral_salida
    out["min_disp_pct"] = min_disp_pct
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max, min_disp_pct):
    spread, media, desv, z, disp_rank = _compute_core(df_a, df_b, ventana)

    n = len(spread)
    idx = spread.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    disp_vals = disp_rank.to_numpy()

    amplitud_ok = disp_vals >= min_disp_pct

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]
        ampl_i = amplitud_ok[i]

        if np.isnan(zi):
            # sin datos suficientes: no se puede evaluar nada, mantener estado
            if posicion != 0:
                barras_en_posicion += 1
            continue

        if posicion == 0:
            if ampl_i and zi < -umbral_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif ampl_i and zi > umbral_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if abs(zi) < umbral_salida or barras_en_posicion >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if abs(zi) < umbral_salida or barras_en_posicion >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto