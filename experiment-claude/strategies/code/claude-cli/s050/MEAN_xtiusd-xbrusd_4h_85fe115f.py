import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (10, 80, "int"),
    "umbral_z": (0.5, 3.0, "float"),
    "n_impulso": (2, 20, "int"),
    "k_imp": (0.5, 4.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, n_impulso, k_imp, hold_max):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    spread = log_a - log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()
    z = (spread - media) / desv

    spread_pasado = spread.shift(n_impulso)
    impulso = (spread - spread_pasado).abs()
    impulso_umbral = k_imp * desv

    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "desv": desv,
            "z": z,
            "impulso": impulso,
            "impulso_umbral": impulso_umbral,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, n_impulso, k_imp, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, n_impulso, k_imp, hold_max)

    z = ind["z"]
    impulso = ind["impulso"]
    impulso_umbral = ind["impulso_umbral"]
    idx = z.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    valid = (~z.isna()) & (~impulso.isna()) & (~impulso_umbral.isna())
    cond_barato = (z < -umbral_z) & (impulso > impulso_umbral) & valid
    cond_caro = (z > umbral_z) & (impulso > impulso_umbral) & valid

    z_vals = z.values
    valid_vals = valid.values
    cond_barato_vals = cond_barato.values
    cond_caro_vals = cond_caro.values

    posicion = 0
    barra_entrada = -1

    for i in range(n):
        if not valid_vals[i]:
            continue

        if posicion == 0:
            if cond_barato_vals[i]:
                entradas_largo.iloc[i] = True
                posicion = 1
                barra_entrada = i
            elif cond_caro_vals[i]:
                entradas_corto.iloc[i] = True
                posicion = -1
                barra_entrada = i

        elif posicion == 1:
            cruza_cero = z_vals[i] >= 0
            tiempo_max = (i - barra_entrada) >= hold_max
            if cruza_cero or tiempo_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barra_entrada = -1

        elif posicion == -1:
            cruza_cero = z_vals[i] <= 0
            tiempo_max = (i - barra_entrada) >= hold_max
            if cruza_cero or tiempo_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barra_entrada = -1

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto