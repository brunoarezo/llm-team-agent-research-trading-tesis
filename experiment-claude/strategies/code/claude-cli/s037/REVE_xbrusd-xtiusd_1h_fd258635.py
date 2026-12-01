import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_ma": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "n_imp": (2, 12, "int"),
    "imp": (1.0, 4.0, "float"),
    "hold_bars": (4, 48, "int"),
}


def _spread_stats(df_a, df_b, n_ma):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b
    media = spread.rolling(window=n_ma, min_periods=n_ma).mean()
    sigma = spread.rolling(window=n_ma, min_periods=n_ma).std()
    z = (spread - media) / sigma
    return spread, media, sigma, z


def indicators(df_a, df_b, n_ma, umbral_z, n_imp, imp, hold_bars):
    spread, media, sigma, z = _spread_stats(df_a, df_b, n_ma)

    delta_spread = spread.diff()
    sigma_delta = delta_spread.rolling(window=n_ma, min_periods=n_ma).std()
    impulso_reciente = delta_spread.rolling(window=n_imp, min_periods=n_imp).sum()
    impulso_z = impulso_reciente / sigma_delta

    idx = df_a.index
    hora = pd.Series(idx.hour, index=idx)
    overlap = (hora >= 13) & (hora < 16)

    out = pd.DataFrame(index=idx)
    out["spread"] = spread
    out["media"] = media
    out["sigma"] = sigma
    out["z"] = z
    out["delta_spread"] = delta_spread
    out["sigma_delta"] = sigma_delta
    out["impulso_reciente"] = impulso_reciente
    out["impulso_z"] = impulso_z
    out["overlap"] = overlap
    return out


def generate_signals(df_a, df_b, n_ma, umbral_z, n_imp, imp, hold_bars):
    ind = indicators(df_a, df_b, n_ma, umbral_z, n_imp, imp, hold_bars)
    z = ind["z"]
    impulso_z = ind["impulso_z"]
    overlap = ind["overlap"]

    valido = z.notna() & impulso_z.notna()

    barato = valido & (z < -umbral_z) & (impulso_z.abs() > imp) & overlap
    caro = valido & (z > umbral_z) & (impulso_z.abs() > imp) & overlap

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_vals = z.values
    barato_vals = barato.values
    caro_vals = caro.values
    valido_vals = valido.values

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0
    k_stop = umbral_z * 2.0

    for i in range(n):
        if not valido_vals[i]:
            if posicion == 1:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
            elif posicion == -1:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
            continue

        zi = z_vals[i]

        if posicion == 0:
            if barato_vals[i]:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif caro_vals[i]:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if (zi >= 0) or (barras_en_pos >= hold_bars) or (abs(zi) > k_stop):
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if (zi <= 0) or (barras_en_pos >= hold_bars) or (abs(zi) > k_stop):
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto