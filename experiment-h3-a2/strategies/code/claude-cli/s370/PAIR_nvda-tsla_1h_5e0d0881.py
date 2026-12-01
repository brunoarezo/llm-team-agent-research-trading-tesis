import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_media": (20, 200, "int"),
    "n_z": (10, 100, "int"),
    "z_ent": (1.0, 3.0, "float"),
    "z_sal": (0.1, 1.5, "float"),
    "hold_max": (5, 100, "int"),
}


def _spread_zscore(df_a, df_b, n_media, n_z):
    common_idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[common_idx, "close"]
    close_b = df_b.loc[common_idx, "close"]

    log_ratio = np.log(close_a) - np.log(close_b)
    media = log_ratio.rolling(window=n_media, min_periods=n_media).mean()
    sigma = log_ratio.rolling(window=n_z, min_periods=n_z).std()

    zscore = (log_ratio - media) / sigma.replace(0.0, np.nan)

    return log_ratio, media, sigma, zscore, common_idx


def indicators(df_a, df_b, n_media, n_z, z_ent, z_sal, hold_max):
    log_ratio, media, sigma, zscore, common_idx = _spread_zscore(df_a, df_b, n_media, n_z)

    out = pd.DataFrame(index=common_idx)
    out["log_ratio"] = log_ratio
    out["media_log_ratio"] = media
    out["sigma_log_ratio"] = sigma
    out["zscore"] = zscore
    out["z_ent_neg"] = -z_ent
    out["z_ent_pos"] = z_ent
    out["z_sal_neg"] = -z_sal
    out["z_sal_pos"] = z_sal

    return out


def generate_signals(df_a, df_b, n_media, n_z, z_ent, z_sal, hold_max):
    log_ratio, media, sigma, zscore, common_idx = _spread_zscore(df_a, df_b, n_media, n_z)

    n = len(common_idx)
    entradas_largo = pd.Series(False, index=common_idx)
    salidas_largo = pd.Series(False, index=common_idx)
    entradas_corto = pd.Series(False, index=common_idx)
    salidas_corto = pd.Series(False, index=common_idx)

    z = zscore.values
    valid = ~np.isnan(z)

    # Estado: 0 = plano, 1 = largo spread, -1 = corto spread
    estado = 0
    barras_en_posicion = 0

    for i in range(n):
        if not valid[i]:
            continue

        zi = z[i]

        if estado == 0:
            if zi < -z_ent:
                entradas_largo.iloc[i] = True
                estado = 1
                barras_en_posicion = 0
            elif zi > z_ent:
                entradas_corto.iloc[i] = True
                estado = -1
                barras_en_posicion = 0
        elif estado == 1:
            barras_en_posicion += 1
            if zi > -z_sal or barras_en_posicion >= hold_max:
                salidas_largo.iloc[i] = True
                estado = 0
                barras_en_posicion = 0
        elif estado == -1:
            barras_en_posicion += 1
            if zi < z_sal or barras_en_posicion >= hold_max:
                salidas_corto.iloc[i] = True
                estado = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto