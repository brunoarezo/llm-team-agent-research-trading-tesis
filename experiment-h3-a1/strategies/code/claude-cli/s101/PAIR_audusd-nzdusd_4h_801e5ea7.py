import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "entry_z": (1.5, 4.0, "float"),
    "exit_z": (0.1, 1.5, "float"),
    "max_hold": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana, entry_z, exit_z, max_hold):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_spread = np.log(close_a) - np.log(close_b)
    media = log_spread.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = log_spread.rolling(window=ventana, min_periods=ventana).std()

    z = (log_spread - media) / desviacion.replace(0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["log_spread"] = log_spread
    out["media"] = media
    out["desviacion"] = desviacion
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, max_hold):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, max_hold)
    z = ind["z"]

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = z.to_numpy()

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            continue

        if posicion == 0:
            if zi < -entry_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zi > entry_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if zi > -exit_z or barras_en_pos >= max_hold:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if zi < exit_z or barras_en_pos >= max_hold:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto