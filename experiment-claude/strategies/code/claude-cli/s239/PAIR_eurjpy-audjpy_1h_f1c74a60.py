import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_win": (5, 60, "int"),
    "n_z": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.5, "float"),
    "vol_max": (1.2, 4.0, "float"),
}


def _spread(df_a, df_b, n_win):
    logret_a = np.log(df_a["close"]).diff()
    logret_b = np.log(df_b["close"]).diff()
    acum_a = logret_a.rolling(n_win).sum()
    acum_b = logret_b.rolling(n_win).sum()
    spread = acum_a - acum_b
    return spread


def indicators(df_a, df_b, n_win, n_z, z_entrada, z_salida, vol_max):
    idx = df_a.index.intersection(df_b.index)
    df_a = df_a.loc[idx]
    df_b = df_b.loc[idx]

    spread = _spread(df_a, df_b, n_win)

    media = spread.rolling(n_z).mean()
    sigma = spread.rolling(n_z).std()
    zscore = (spread - media) / sigma.replace(0.0, np.nan)

    n_reg = n_z * 3
    vol_real = spread.diff().rolling(n_z).std()
    vol_mediana = vol_real.rolling(n_reg, min_periods=n_z).median()
    vol_ratio = vol_real / vol_mediana.replace(0.0, np.nan)

    out = pd.DataFrame(index=idx)
    out["spread"] = spread
    out["media"] = media
    out["sigma"] = sigma
    out["zscore"] = zscore
    out["vol_real"] = vol_real
    out["vol_mediana"] = vol_mediana
    out["vol_ratio"] = vol_ratio
    return out


def generate_signals(df_a, df_b, n_win, n_z, z_entrada, z_salida, vol_max):
    ind = indicators(df_a, df_b, n_win, n_z, z_entrada, z_salida, vol_max)
    z = ind["zscore"]
    vol_ratio = ind["vol_ratio"]

    valido = z.notna() & vol_ratio.notna()
    filtro_vol = vol_ratio <= vol_max

    entradas_largo = valido & filtro_vol & (z < -z_entrada)
    entradas_corto = valido & filtro_vol & (z > z_entrada)

    salidas_largo = valido & (z > -z_salida)
    salidas_corto = valido & (z < z_salida)

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    solapado = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~solapado
    entradas_corto = entradas_corto & ~solapado

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto