import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_z": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "hold_base": (10, 80, "int"),
}


def _log_ratio_stats(df_a, df_b, n_z):
    common_idx = df_a.index.intersection(df_b.index)
    close_a = df_a["close"].reindex(common_idx)
    close_b = df_b["close"].reindex(common_idx)

    log_ratio = np.log(close_a / close_b)
    media = log_ratio.rolling(window=n_z, min_periods=n_z).mean()
    sigma = log_ratio.rolling(window=n_z, min_periods=n_z).std()
    z = (log_ratio - media) / sigma

    sigma_pct_min = sigma.rolling(window=500, min_periods=100).quantile(0.0)
    sigma_mediana = sigma.rolling(window=500, min_periods=100).median()
    vol_ratio = sigma / sigma_mediana

    return common_idx, log_ratio, media, sigma, z, sigma_pct_min, vol_ratio


def indicators(df_a, df_b, n_z, umbral_z, umbral_salida, hold_base):
    common_idx, log_ratio, media, sigma, z, sigma_pct_min, vol_ratio = _log_ratio_stats(
        df_a, df_b, n_z
    )

    horizonte = hold_base / vol_ratio
    horizonte = horizonte.clip(lower=2)

    out = pd.DataFrame(index=common_idx)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["sigma"] = sigma
    out["z"] = z
    out["sigma_pct_min_500"] = sigma_pct_min
    out["vol_ratio"] = vol_ratio
    out["horizonte_max"] = horizonte
    return out


def generate_signals(df_a, df_b, n_z, umbral_z, umbral_salida, hold_base):
    common_idx, log_ratio, media, sigma, z, sigma_pct_min, vol_ratio = _log_ratio_stats(
        df_a, df_b, n_z
    )

    horizonte_max = (hold_base / vol_ratio).clip(lower=2)

    valido = sigma > sigma_pct_min
    z_valido = z.where(valido, other=np.nan)

    n = len(common_idx)
    entradas_largo = pd.Series(False, index=common_idx)
    salidas_largo = pd.Series(False, index=common_idx)
    entradas_corto = pd.Series(False, index=common_idx)
    salidas_corto = pd.Series(False, index=common_idx)

    z_vals = z_valido.to_numpy()
    horizonte_vals = horizonte_max.to_numpy()

    posicion = 0  # 0 sin posicion, 1 largo spread, -1 corto spread
    barras_en_pos = 0

    entradas_largo_arr = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)
    entradas_corto_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        zi = z_vals[i]
        hi = horizonte_vals[i]

        if np.isnan(zi):
            if posicion != 0:
                barras_en_pos += 1
                if not np.isnan(hi) and barras_en_pos >= hi:
                    if posicion == 1:
                        salidas_largo_arr[i] = True
                    else:
                        salidas_corto_arr[i] = True
                    posicion = 0
                    barras_en_pos = 0
            continue

        if posicion == 0:
            if zi < -umbral_z:
                entradas_largo_arr[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zi > umbral_z:
                entradas_corto_arr[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if zi >= -umbral_salida:
                salidas_largo_arr[i] = True
                posicion = 0
                barras_en_pos = 0
            elif not np.isnan(hi) and barras_en_pos >= hi:
                salidas_largo_arr[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if zi <= umbral_salida:
                salidas_corto_arr[i] = True
                posicion = 0
                barras_en_pos = 0
            elif not np.isnan(hi) and barras_en_pos >= hi:
                salidas_corto_arr[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo_arr, index=common_idx)
    salidas_largo = pd.Series(salidas_largo_arr, index=common_idx)
    entradas_corto = pd.Series(entradas_corto_arr, index=common_idx)
    salidas_corto = pd.Series(salidas_corto_arr, index=common_idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto