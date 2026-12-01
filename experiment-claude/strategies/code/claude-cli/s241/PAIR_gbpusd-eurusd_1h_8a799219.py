import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_choque": (0.5, 3.0, "float"),
    "hold_max": (2, 48, "int"),
}

BETA_FIJA = 1.0


def indicators(df_a, df_b, ventana, umbral_z, umbral_choque, hold_max):
    close_a = df_a["close"].astype(float)
    close_b = df_b["close"].astype(float)

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - BETA_FIJA * log_b
    media_spread = spread.rolling(ventana, min_periods=ventana).mean()
    desv_spread = spread.rolling(ventana, min_periods=ventana).std()
    z = (spread - media_spread) / desv_spread

    ret_a = log_a.diff()
    ret_b = log_b.diff()
    desv_ret_b = ret_b.rolling(ventana, min_periods=ventana).std()

    choque_comun = (
        (ret_b.abs() > umbral_choque * desv_ret_b)
        & (np.sign(ret_a) == np.sign(ret_b))
        & (ret_a != 0)
        & (ret_b != 0)
    ).fillna(False)

    out = pd.DataFrame(
        {
            "spread": spread,
            "media_spread": media_spread,
            "desv_spread": desv_spread,
            "z": z,
            "ret_a": ret_a,
            "ret_b": ret_b,
            "desv_ret_b": desv_ret_b,
            "choque_comun": choque_comun,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_choque, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_choque, hold_max)

    z = ind["z"]
    choque_comun = ind["choque_comun"]

    spread_barato = ((z < -umbral_z) & choque_comun).fillna(False)
    spread_caro = ((z > umbral_z) & choque_comun).fillna(False)

    n = len(df_a)
    idx = df_a.index

    z_vals = z.to_numpy()
    spread_barato_vals = spread_barato.to_numpy()
    spread_caro_vals = spread_caro.to_numpy()

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    position = 0
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]

        if position == 0:
            if spread_barato_vals[i]:
                entradas_largo[i] = True
                position = 1
                bars_in_pos = 0
            elif spread_caro_vals[i]:
                entradas_corto[i] = True
                position = -1
                bars_in_pos = 0

        elif position == 1:
            bars_in_pos += 1
            cruza_cero = (not np.isnan(zi)) and (zi >= 0.0)
            if cruza_cero or bars_in_pos >= hold_max:
                salidas_largo[i] = True
                position = 0
                bars_in_pos = 0

        elif position == -1:
            bars_in_pos += 1
            cruza_cero = (not np.isnan(zi)) and (zi <= 0.0)
            if cruza_cero or bars_in_pos >= hold_max:
                salidas_corto[i] = True
                position = 0
                bars_in_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto