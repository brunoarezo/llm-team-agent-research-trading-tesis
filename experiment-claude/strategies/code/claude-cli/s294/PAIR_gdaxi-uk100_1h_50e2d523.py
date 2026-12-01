import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_win": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "vol_max": (0.5, 2.5, "float"),
    "hold_max": (10, 200, "int"),
}


def _core(df_a, df_b, z_win, z_entrada, z_salida, vol_max, hold_max):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    log_ratio = np.log(close_a / close_b)

    media = log_ratio.rolling(z_win, min_periods=z_win).mean()
    std = log_ratio.rolling(z_win, min_periods=z_win).std()
    zscore = (log_ratio - media) / std.replace(0.0, np.nan)

    ret_ratio = log_ratio.diff()
    vol_local = ret_ratio.rolling(z_win, min_periods=z_win).std()
    vol_mediana = vol_local.rolling(250, min_periods=250).median()
    vol_ratio = vol_local / vol_mediana.replace(0.0, np.nan)

    filtro_vol = vol_ratio < vol_max

    return log_ratio, media, std, zscore, vol_local, vol_mediana, vol_ratio, filtro_vol


def indicators(df_a, df_b, z_win, z_entrada, z_salida, vol_max, hold_max):
    (log_ratio, media, std, zscore, vol_local,
     vol_mediana, vol_ratio, filtro_vol) = _core(
        df_a, df_b, z_win, z_entrada, z_salida, vol_max, hold_max
    )

    out = pd.DataFrame({
        "log_ratio": log_ratio,
        "media": media,
        "std": std,
        "zscore": zscore,
        "vol_local": vol_local,
        "vol_mediana": vol_mediana,
        "vol_ratio": vol_ratio,
        "filtro_vol": filtro_vol,
    })
    return out


def generate_signals(df_a, df_b, z_win, z_entrada, z_salida, vol_max, hold_max):
    (log_ratio, media, std, zscore, vol_local,
     vol_mediana, vol_ratio, filtro_vol) = _core(
        df_a, df_b, z_win, z_entrada, z_salida, vol_max, hold_max
    )

    idx = zscore.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = zscore.to_numpy()
    filtro_vals = filtro_vol.to_numpy()
    valid = ~np.isnan(z_vals) & ~pd.isna(filtro_vals)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    entradas_largo_np = np.zeros(n, dtype=bool)
    salidas_largo_np = np.zeros(n, dtype=bool)
    entradas_corto_np = np.zeros(n, dtype=bool)
    salidas_corto_np = np.zeros(n, dtype=bool)

    for i in range(n):
        if not valid[i]:
            if en_largo:
                barras_en_pos += 1
            elif en_corto:
                barras_en_pos += 1
            continue

        z = z_vals[i]
        filtro_ok = bool(filtro_vals[i])

        if en_largo:
            barras_en_pos += 1
            if z >= -z_salida or barras_en_pos >= hold_max:
                salidas_largo_np[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            if z <= z_salida or barras_en_pos >= hold_max:
                salidas_corto_np[i] = True
                en_corto = False
                barras_en_pos = 0
        else:
            if filtro_ok and z <= -z_entrada:
                entradas_largo_np[i] = True
                en_largo = True
                barras_en_pos = 0
            elif filtro_ok and z >= z_entrada:
                entradas_corto_np[i] = True
                en_corto = True
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo_np, index=idx)
    salidas_largo = pd.Series(salidas_largo_np, index=idx)
    entradas_corto = pd.Series(entradas_corto_np, index=idx)
    salidas_corto = pd.Series(salidas_corto_np, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto