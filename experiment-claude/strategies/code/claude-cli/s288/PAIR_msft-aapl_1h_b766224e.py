import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_z": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "max_barras": (5, 100, "int"),
    "z_stop": (2.0, 5.0, "float"),
}


def indicators(df_a, df_b, n_z, z_entrada, z_salida, max_barras, z_stop):
    log_ratio = np.log(df_a["close"] / df_b["close"])

    # Media y desviación calculadas SOLO con barras anteriores ya cerradas:
    # se desplaza la serie una barra antes de calcular el rolling.
    prev_log_ratio = log_ratio.shift(1)
    media = prev_log_ratio.rolling(window=n_z, min_periods=n_z).mean()
    desv = prev_log_ratio.rolling(window=n_z, min_periods=n_z).std()

    z = (log_ratio - media) / desv
    z = z.replace([np.inf, -np.inf], np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    return out


def generate_signals(df_a, df_b, n_z, z_entrada, z_salida, max_barras, z_stop):
    ind = indicators(df_a, df_b, n_z, z_entrada, z_salida, max_barras, z_stop)
    z = ind["z"]
    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()

    state = 0  # 0 = plano, 1 = largo spread (msft-aapl), -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        if np.isnan(zi):
            continue

        if state == 0:
            if zi < -z_entrada:
                entradas_largo.iloc[i] = True
                state = 1
                bars_in_pos = 0
            elif zi > z_entrada:
                entradas_corto.iloc[i] = True
                state = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            exit_now = False

            if state == 1:
                # spread comprado barato: sale al revertir a la media o si sigue cayendo (stop)
                if zi >= -z_salida:
                    exit_now = True
                elif zi <= -z_stop:
                    exit_now = True
            else:  # state == -1
                # spread vendido caro: sale al revertir a la media o si sigue subiendo (stop)
                if zi <= z_salida:
                    exit_now = True
                elif zi >= z_stop:
                    exit_now = True

            if not exit_now and bars_in_pos >= max_barras:
                exit_now = True

            if exit_now:
                if state == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                state = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto