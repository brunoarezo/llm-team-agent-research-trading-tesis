import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "z_stop": (3.0, 8.0, "float"),
    "vol_min_mult": (0.3, 1.0, "float"),
}


def indicators(df_a, df_b, ventana, umbral_z, z_salida, z_stop, vol_min_mult):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = (log_a - log_b).reindex(df_a.index)

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std(ddof=0)

    ventana_larga = 4 * ventana
    desv_larga = spread.rolling(window=ventana_larga, min_periods=ventana_larga).std(ddof=0)

    z = (spread - media) / desv

    dispersion_ok = desv > (vol_min_mult * desv_larga)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media_spread"] = media
    out["desv_spread"] = desv
    out["desv_spread_larga"] = desv_larga
    out["z"] = z
    out["dispersion_ok"] = dispersion_ok

    return out


def generate_signals(df_a, df_b, ventana, umbral_z, z_salida, z_stop, vol_min_mult):
    ind = indicators(df_a, df_b, ventana, umbral_z, z_salida, z_stop, vol_min_mult)

    z = ind["z"]
    dispersion_ok = ind["dispersion_ok"].fillna(False)

    z_valid = z.notna()

    entradas_largo = (z < -umbral_z) & dispersion_ok & z_valid
    entradas_corto = (z > umbral_z) & dispersion_ok & z_valid

    # Exclusividad estricta entre las dos entradas (por construcción no pueden
    # coincidir, pero se refuerza explícitamente).
    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    salidas_largo = ((z > -z_salida) | (z < -z_stop)) & z_valid
    salidas_corto = ((z < z_salida) | (z > z_stop)) & z_valid

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto