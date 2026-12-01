import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_z": (20, 200, "int"),
    "umbral_z_entrada": (1.0, 3.0, "float"),
    "umbral_z_salida": (0.1, 1.0, "float"),
    "n_vol": (10, 80, "int"),
    "k_vol": (1.05, 1.8, "float"),
}


def indicators(df_a, df_b, n_z, umbral_z_entrada, umbral_z_salida, n_vol, k_vol):
    close_a = df_a["close"]
    close_b = df_b["close"]

    ratio = close_a / close_b
    media = ratio.rolling(window=n_z, min_periods=n_z).mean()
    desv = ratio.rolling(window=n_z, min_periods=n_z).std(ddof=0)
    z = (ratio - media) / desv.replace(0.0, np.nan)

    ret_a = close_a.pct_change()
    ret_b = close_b.pct_change()

    vol_a = ret_a.rolling(window=n_vol, min_periods=n_vol).std(ddof=0)
    vol_b = ret_b.rolling(window=n_vol, min_periods=n_vol).std(ddof=0)

    # ratio de volatilidad relativa (siempre >= 1 por construccion)
    vol_ratio_raw = vol_a / vol_b.replace(0.0, np.nan)
    vol_ratio = vol_ratio_raw.where(vol_ratio_raw >= 1.0, 1.0 / vol_ratio_raw.replace(0.0, np.nan))

    filtro_vol_activo = vol_ratio >= k_vol

    out = pd.DataFrame(index=df_a.index)
    out["ratio"] = ratio
    out["media_ratio"] = media
    out["desv_ratio"] = desv
    out["z"] = z
    out["vol_a"] = vol_a
    out["vol_b"] = vol_b
    out["vol_ratio"] = vol_ratio
    out["filtro_vol_activo"] = filtro_vol_activo
    return out


def generate_signals(df_a, df_b, n_z, umbral_z_entrada, umbral_z_salida, n_vol, k_vol):
    ind = indicators(df_a, df_b, n_z, umbral_z_entrada, umbral_z_salida, n_vol, k_vol)
    z = ind["z"]
    filtro_vol_activo = ind["filtro_vol_activo"].fillna(False)

    valido = z.notna() & ind["vol_ratio"].notna()

    entradas_largo = valido & filtro_vol_activo & (z < -umbral_z_entrada)
    entradas_corto = valido & filtro_vol_activo & (z > umbral_z_entrada)

    salida_por_z = z.abs() < umbral_z_salida
    salida_por_vol = (~filtro_vol_activo) & ind["vol_ratio"].notna()

    salidas_largo = salida_por_z | salida_por_vol
    salidas_corto = salida_por_z | salida_por_vol

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto