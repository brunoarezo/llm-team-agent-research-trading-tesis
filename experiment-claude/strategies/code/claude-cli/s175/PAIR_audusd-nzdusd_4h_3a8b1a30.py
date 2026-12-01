import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana_z": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "mult_vol": (1.0, 3.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana_z, umbral_z, mult_vol, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a) - np.log(close_b)

    media = log_ratio.rolling(window=ventana_z, min_periods=ventana_z).mean()
    desv = log_ratio.rolling(window=ventana_z, min_periods=ventana_z).std(ddof=0)
    desv_safe = desv.replace(0.0, np.nan)

    zscore = (log_ratio - media) / desv_safe

    ret_ratio = log_ratio.diff()
    vol_reciente = ret_ratio.rolling(window=5, min_periods=5).std(ddof=0)
    vol_media = ret_ratio.rolling(window=ventana_z, min_periods=ventana_z).std(ddof=0)

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["desv"] = desv
    out["zscore"] = zscore
    out["vol_reciente"] = vol_reciente
    out["vol_media"] = vol_media
    return out


def generate_signals(df_a, df_b, ventana_z, umbral_z, mult_vol, hold_max):
    ind = indicators(df_a, df_b, ventana_z, umbral_z, mult_vol, hold_max)
    zscore = ind["zscore"]
    vol_reciente = ind["vol_reciente"]
    vol_media = ind["vol_media"]

    n = len(zscore)
    idx = zscore.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = zscore.to_numpy()
    vol_r_vals = vol_reciente.to_numpy()
    vol_m_vals = vol_media.to_numpy()

    z_prev = np.roll(z_vals, 1)
    z_prev[0] = np.nan

    calma = vol_r_vals <= (mult_vol * vol_m_vals)

    valido = (
        ~np.isnan(z_vals)
        & ~np.isnan(z_prev)
        & ~np.isnan(vol_r_vals)
        & ~np.isnan(vol_m_vals)
    )

    entra_largo_raw = valido & calma & (z_vals < -umbral_z)
    entra_corto_raw = valido & calma & (z_vals > umbral_z)

    cruza_cero = valido & (
        ((z_prev < 0) & (z_vals >= 0)) | ((z_prev > 0) & (z_vals <= 0))
    )

    posicion = 0  # 0 = plana, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        if posicion == 0:
            if entra_largo_raw[i]:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif entra_corto_raw[i]:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if cruza_cero[i] or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if cruza_cero[i] or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto