import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.0, 1.0, "float"),
    "hold_max": (10, 150, "int"),
    "vol_lookback": (200, 800, "int"),
}


def _spread_stats(df_a, df_b, ventana, vol_lookback):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b
    media = spread.rolling(ventana).mean()
    desv = spread.rolling(ventana).std()
    zscore = (spread - media) / desv
    # percentil 75 de la propia desviación móvil, calculado solo con datos
    # pasados (rolling), para detectar dislocación estructural de volatilidad
    vol_q75 = desv.rolling(vol_lookback).quantile(0.75)
    return spread, media, desv, zscore, vol_q75


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max, vol_lookback):
    spread, media, desv, zscore, vol_q75 = _spread_stats(df_a, df_b, ventana, vol_lookback)
    vol_dislocada = desv > vol_q75
    out = pd.DataFrame(
        {
            "spread": spread,
            "media_spread": media,
            "desv_spread": desv,
            "zscore": zscore,
            "vol_q75": vol_q75,
            "vol_dislocada": vol_dislocada,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max, vol_lookback):
    spread, media, desv, zscore, vol_q75 = _spread_stats(df_a, df_b, ventana, vol_lookback)

    idx = df_a.index
    n = len(idx)

    z = zscore.to_numpy()
    d = desv.to_numpy()
    q = vol_q75.to_numpy()

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    for i in range(n):
        zi, di, qi = z[i], d[i], q[i]

        if np.isnan(zi) or np.isnan(di) or np.isnan(qi):
            continue

        vol_ok = di <= qi  # no está en el cuartil superior de dispersion reciente

        if en_largo:
            barras_en_pos += 1
            if zi > -umbral_salida or barras_en_pos >= hold_max:
                salidas_largo[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            if zi < umbral_salida or barras_en_pos >= hold_max:
                salidas_corto[i] = True
                en_corto = False
                barras_en_pos = 0
        else:
            if zi < -umbral_z and vol_ok:
                entradas_largo[i] = True
                en_largo = True
                barras_en_pos = 0
            elif zi > umbral_z and vol_ok:
                entradas_corto[i] = True
                en_corto = True
                barras_en_pos = 0

    return (
        pd.Series(entradas_largo, index=idx),
        pd.Series(salidas_largo, index=idx),
        pd.Series(entradas_corto, index=idx),
        pd.Series(salidas_corto, index=idx),
    )