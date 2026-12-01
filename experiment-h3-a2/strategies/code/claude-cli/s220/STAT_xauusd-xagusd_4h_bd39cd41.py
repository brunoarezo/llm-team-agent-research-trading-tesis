import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "ventana_z": (20, 200, "int"),
    "vol_n": (10, 80, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.5, "float"),
}


def indicators(df_a, df_b, ventana, ventana_z, vol_n, z_in, z_out):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    r_a = log_a - log_a.shift(ventana)
    r_b = log_b - log_b.shift(ventana)

    spread = r_b - r_a

    media = spread.rolling(ventana_z).mean()
    desv = spread.rolling(ventana_z).std()

    z = (spread - media) / desv

    # Filtro de régimen: volatilidad realizada del oro por encima de su
    # mediana histórica expansiva (solo información pasada, sin usar
    # estadísticos calculados sobre la serie completa).
    ret_a = log_a.diff()
    vol_a = ret_a.rolling(vol_n).std()
    vol_mediana = vol_a.expanding(min_periods=vol_n).median()
    regimen_activo = vol_a > vol_mediana

    df = pd.DataFrame(
        {
            "r_a": r_a,
            "r_b": r_b,
            "spread": spread,
            "media_spread": media,
            "desv_spread": desv,
            "z": z,
            "vol_a": vol_a,
            "vol_mediana": vol_mediana,
            "regimen_activo": regimen_activo,
        },
        index=close_a.index,
    )
    return df


def generate_signals(df_a, df_b, ventana, ventana_z, vol_n, z_in, z_out):
    z_stop = z_in + max(z_in, 1.0)  # divergencia: umbral de invalidación por encima de la entrada

    ind = indicators(df_a, df_b, ventana, ventana_z, vol_n, z_in, z_out)
    z = ind["z"]
    regimen = ind["regimen_activo"].fillna(False)

    valid = z.notna()

    entradas_largo = valid & regimen & (z < -z_in)
    entradas_corto = valid & regimen & (z > z_in)

    # Asegurar exclusión mutua (por construcción ya lo son, z no puede ser
    # simultáneamente < -z_in y > z_in, pero se refuerza explícitamente)
    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    convergencia = valid & (z.abs() < z_out)
    divergencia = valid & (z.abs() > z_stop)

    salidas_largo = convergencia | divergencia
    salidas_corto = convergencia | divergencia

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto