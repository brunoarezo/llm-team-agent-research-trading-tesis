import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_win": (150, 350, "int"),
    "disp_win": (10, 40, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "disp_max": (0.4, 1.0, "float"),
}


def _residual(df_a, df_b):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    r = (log_a - log_b).reindex(df_a.index.union(df_b.index)).sort_index()
    r = r.loc[df_a.index.intersection(df_b.index)]
    return r


def indicators(df_a, df_b, z_win, disp_win, entry_z, exit_z, disp_max):
    z_win = int(z_win)
    disp_win = int(disp_win)

    idx = df_a.index.intersection(df_b.index)
    r = np.log(df_a.loc[idx, "close"]) - np.log(df_b.loc[idx, "close"])

    min_p = max(2, z_win // 3)
    media = r.rolling(z_win, min_periods=min_p).mean()
    desviacion = r.rolling(z_win, min_periods=min_p).std()

    min_p_short = max(2, disp_win // 2)
    desv_corta = r.rolling(disp_win, min_periods=min_p_short).std()

    z = (r - media) / desviacion.replace(0.0, np.nan)
    ratio_disp = desv_corta / desviacion.replace(0.0, np.nan)

    out = pd.DataFrame(index=idx)
    out["residuo"] = r
    out["media"] = media
    out["desviacion"] = desviacion
    out["desv_corta"] = desv_corta
    out["ratio_disp"] = ratio_disp
    out["z"] = z
    return out


def generate_signals(df_a, df_b, z_win, disp_win, entry_z, exit_z, disp_max):
    ind = indicators(df_a, df_b, z_win, disp_win, entry_z, exit_z, disp_max)
    z = ind["z"]
    ratio_disp = ind["ratio_disp"]

    valid = z.notna() & ratio_disp.notna()
    comprimido = ratio_disp < disp_max

    spread_barato = valid & comprimido & (z < -entry_z)
    spread_caro = valid & comprimido & (z > entry_z)

    banda_interior = valid & (z.abs() < exit_z)

    entradas_largo = spread_barato
    entradas_corto = spread_caro
    salidas_largo = banda_interior
    salidas_corto = banda_interior

    # Exclusividad estricta entre las cuatro señales en la misma barra.
    entradas_largo = entradas_largo & ~entradas_corto
    salidas_largo = salidas_largo & ~entradas_largo & ~entradas_corto
    salidas_corto = salidas_corto & ~entradas_largo & ~entradas_corto

    entradas_largo = entradas_largo.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto