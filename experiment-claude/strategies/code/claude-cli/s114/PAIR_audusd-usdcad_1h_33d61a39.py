import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_win": (24, 400, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.2, "float"),
    "z_stop": (2.5, 6.0, "float"),
    "max_hold": (12, 300, "int"),
}


def indicators(df_a, df_b, z_win, z_entry, z_exit, z_stop, max_hold):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a + log_b
    media = spread.rolling(window=z_win, min_periods=z_win).mean()
    desv = spread.rolling(window=z_win, min_periods=z_win).std()

    z = (spread - media) / desv

    out = pd.DataFrame(index=df_a.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    return out


def generate_signals(df_a, df_b, z_win, z_entry, z_exit, z_stop, max_hold):
    ind = indicators(df_a, df_b, z_win, z_entry, z_exit, z_stop, max_hold)
    z = ind["z"]

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    z_vals = z.to_numpy()

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            continue

        if posicion == 0:
            if zi < -z_entry:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif zi > z_entry:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            salir = False

            if abs(zi) < z_exit:
                salir = True
            elif abs(zi) > z_stop:
                salir = True
            elif barras_en_posicion >= max_hold:
                salir = True

            if salir:
                if posicion == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto