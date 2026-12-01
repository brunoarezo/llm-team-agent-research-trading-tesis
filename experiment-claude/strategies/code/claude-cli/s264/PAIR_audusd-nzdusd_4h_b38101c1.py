import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (60, 400, "int"),
    "z_entrada": (1.2, 3.5, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "hold_max": (10, 80, "int"),
    "vol_pctl_min": (0.05, 0.5, "float"),
}


def _spread_stats(df_a, df_b, lookback):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b
    media = spread.rolling(lookback, min_periods=lookback).mean()
    desv = spread.rolling(lookback, min_periods=lookback).std()
    z = (spread - media) / desv.replace(0.0, np.nan)
    return spread, media, desv, z


def indicators(df_a, df_b, lookback, z_entrada, z_salida, hold_max, vol_pctl_min):
    spread, media, desv, z = _spread_stats(df_a, df_b, lookback)

    # percentil móvil de la propia desviación del spread, usando solo el pasado
    desv_pctl = desv.rolling(lookback, min_periods=lookback).apply(
        lambda x: (x < x[-1]).mean() if not np.isnan(x[-1]) else np.nan,
        raw=True,
    )

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media_spread"] = media
    out["desv_spread"] = desv
    out["z"] = z
    out["desv_percentil"] = desv_pctl
    return out


def generate_signals(df_a, df_b, lookback, z_entrada, z_salida, hold_max, vol_pctl_min):
    ind = indicators(df_a, df_b, lookback, z_entrada, z_salida, hold_max, vol_pctl_min)
    z = ind["z"]
    desv_pctl = ind["desv_percentil"]

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    dp_vals = desv_pctl.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        dpi = dp_vals[i]

        if np.isnan(zi) or np.isnan(dpi):
            continue

        if posicion == 0:
            dispersion_valida = dpi >= vol_pctl_min
            if dispersion_valida and zi < -z_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif dispersion_valida and zi > z_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            if posicion == 1:
                if abs(zi) < z_salida or barras_en_pos >= hold_max:
                    salidas_largo.iloc[i] = True
                    posicion = 0
                    barras_en_pos = 0
            elif posicion == -1:
                if abs(zi) < z_salida or barras_en_pos >= hold_max:
                    salidas_corto.iloc[i] = True
                    posicion = 0
                    barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto