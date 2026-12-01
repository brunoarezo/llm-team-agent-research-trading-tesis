import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_z": (10, 120, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.0, 1.5, "float"),
    "hold_max": (10, 200, "int"),
    "vol_min_pct": (0.0, 0.5, "float"),
}


def indicators(df_a, df_b, n_z, z_entrada, z_salida, hold_max, vol_min_pct):
    close_a = df_a["close"]
    close_b = df_b["close"].reindex(close_a.index).ffill()

    log_ratio = np.log(close_a) - np.log(close_b)
    media = log_ratio.rolling(n_z).mean()
    sigma = log_ratio.rolling(n_z).std()
    zscore = (log_ratio - media) / sigma
    sigma_umbral = sigma.expanding(min_periods=n_z).quantile(vol_min_pct)

    out = pd.DataFrame(
        {
            "log_ratio": log_ratio,
            "media": media,
            "sigma": sigma,
            "zscore": zscore,
            "sigma_umbral": sigma_umbral,
        },
        index=close_a.index,
    )
    return out


def generate_signals(df_a, df_b, n_z, z_entrada, z_salida, hold_max, vol_min_pct):
    ind = indicators(df_a, df_b, n_z, z_entrada, z_salida, hold_max, vol_min_pct)

    idx = ind.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    zscore = ind["zscore"].values
    sigma = ind["sigma"].values
    sigma_umbral = ind["sigma_umbral"].values

    position = 0
    entry_i = -1

    for i in range(n):
        z = zscore[i]
        if np.isnan(z):
            continue

        if position == 0:
            vol_ok = (not np.isnan(sigma_umbral[i])) and (sigma[i] >= sigma_umbral[i])
            if not vol_ok:
                continue
            if z <= -z_entrada:
                position = 1
                entry_i = i
                entradas_largo.iat[i] = True
            elif z >= z_entrada:
                position = -1
                entry_i = i
                entradas_corto.iat[i] = True

        elif position == 1:
            bars_held = i - entry_i
            if abs(z) <= z_salida or bars_held >= hold_max:
                salidas_largo.iat[i] = True
                position = 0
                entry_i = -1

        elif position == -1:
            bars_held = i - entry_i
            if abs(z) <= z_salida or bars_held >= hold_max:
                salidas_corto.iat[i] = True
                position = 0
                entry_i = -1

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto