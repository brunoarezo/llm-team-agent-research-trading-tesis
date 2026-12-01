import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "n_corr": (10, 120, "int"),
    "corr_min": (0.2, 0.8, "float"),
    "z_salida": (0.1, 1.0, "float"),
}


def _log_spread(df_a, df_b):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]
    spread = np.log(close_a) - np.log(close_b)
    return close_a, close_b, spread


def indicators(df_a, df_b, ventana, umbral_z, n_corr, corr_min, z_salida):
    close_a, close_b, spread = _log_spread(df_a, df_b)

    media = spread.rolling(ventana).mean()
    desv = spread.rolling(ventana).std()

    z_raw = (spread - media) / desv
    # Usar solo informacion de barras ya cerradas: desplazar una barra
    z = z_raw.shift(1)

    ret_a = close_a.pct_change()
    ret_b = close_b.pct_change()
    corr_raw = ret_a.rolling(n_corr).corr(ret_b)
    corr = corr_raw.shift(1)

    z_stop = umbral_z + 2.0  # ruptura de relacion muy por encima del umbral de entrada

    out = pd.DataFrame(index=spread.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["corr"] = corr
    out["umbral_z"] = umbral_z
    out["z_salida"] = z_salida
    out["z_stop"] = z_stop
    out["corr_min"] = corr_min

    return out


def generate_signals(df_a, df_b, ventana, umbral_z, n_corr, corr_min, z_salida):
    ind = indicators(df_a, df_b, ventana, umbral_z, n_corr, corr_min, z_salida)

    z = ind["z"]
    corr = ind["corr"]
    z_stop = ind["z_stop"]

    valido = z.notna() & corr.notna()
    filtro_corr = corr > corr_min

    entradas_largo = valido & filtro_corr & (z < -umbral_z)
    entradas_corto = valido & filtro_corr & (z > umbral_z)

    # Exclusividad garantizada: las condiciones de entrada son mutuamente excluyentes
    # (z no puede ser simultaneamente < -umbral_z y > umbral_z)

    salidas_largo = valido & ((z > -z_salida) | (z.abs() > z_stop))
    salidas_corto = valido & ((z < z_salida) | (z.abs() > z_stop))

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto