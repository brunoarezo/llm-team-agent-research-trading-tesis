import numpy as np
import pandas as pd

PARAM_SPACE = {
    "beta_win": (20, 200, "int"),
    "z_win": (10, 120, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "hold_max": (5, 100, "int"),
}


def indicators(df_a, df_b, beta_win, z_win, entry_z, exit_z, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    ret_a = log_a.diff()
    ret_b = log_b.diff()

    std_a = ret_a.rolling(beta_win).std()
    std_b = ret_b.rolling(beta_win).std()

    # beta como ratio de volatilidades (todo con datos ya cerrados)
    beta = (std_a / std_b).replace([np.inf, -np.inf], np.nan)

    residuo = log_a - beta * log_b

    media_z = residuo.rolling(z_win).mean()
    desv_z = residuo.rolling(z_win).std()

    z = (residuo - media_z) / desv_z
    z = z.replace([np.inf, -np.inf], np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["beta"] = beta
    out["residuo"] = residuo
    out["media_z"] = media_z
    out["desv_z"] = desv_z
    out["z"] = z

    return out


def generate_signals(df_a, df_b, beta_win, z_win, entry_z, exit_z, hold_max):
    ind = indicators(df_a, df_b, beta_win, z_win, entry_z, exit_z, hold_max)
    z = ind["z"]

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    posicion = 0  # 0: plano, 1: largo spread, -1: corto spread
    barras_en_posicion = 0

    z_vals = z.to_numpy()

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            # sin dato valido: no se puede evaluar entrada ni salida por z,
            # pero el limite de barras sigue corriendo si ya estamos dentro
            if posicion != 0:
                barras_en_posicion += 1
                if barras_en_posicion >= hold_max:
                    if posicion == 1:
                        salidas_largo.iloc[i] = True
                    else:
                        salidas_corto.iloc[i] = True
                    posicion = 0
                    barras_en_posicion = 0
            continue

        if posicion == 0:
            if zi < -entry_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif zi > entry_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            salir_por_reversion = abs(zi) < exit_z
            salir_por_tiempo = barras_en_posicion >= hold_max

            if posicion == 1 and (salir_por_reversion or salir_por_tiempo):
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
            elif posicion == -1 and (salir_por_reversion or salir_por_tiempo):
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto