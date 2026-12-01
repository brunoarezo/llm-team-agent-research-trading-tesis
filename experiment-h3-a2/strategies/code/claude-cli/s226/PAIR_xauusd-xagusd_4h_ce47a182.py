import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_ret": (5, 40, "int"),
    "n_dist": (20, 150, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, n_ret, n_dist, umbral_z, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    ret_a = log_a - log_a.shift(n_ret)
    ret_b = log_b - log_b.shift(n_ret)

    # exceso de retorno de la plata (b) sobre el oro (a)
    d = ret_b - ret_a

    sigma_d = d.rolling(window=n_dist, min_periods=n_dist).std(ddof=0)

    zd = d / sigma_d

    out = pd.DataFrame(index=df_a.index)
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["d"] = d
    out["sigma_d"] = sigma_d
    out["zd"] = zd
    return out


def generate_signals(df_a, df_b, n_ret, n_dist, umbral_z, hold_max):
    ind = indicators(df_a, df_b, n_ret, n_dist, umbral_z, hold_max)
    zd = ind["zd"]

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    zd_vals = zd.to_numpy()

    # estado: 0 = plano, 1 = largo spread (long A / short B), -1 = corto spread
    posicion = 0
    barras_en_pos = 0

    for i in range(n):
        z = zd_vals[i]

        if np.isnan(z):
            continue

        if posicion == 0:
            if z > umbral_z:
                # plata corrió de más -> comprar oro, vender plata (largo spread)
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif z < -umbral_z:
                # plata se quedó de más -> vender oro, comprar plata (corto spread)
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            salir = False

            if posicion == 1 and z <= 0:
                salir = True
            elif posicion == -1 and z >= 0:
                salir = True
            elif barras_en_pos >= hold_max:
                salir = True

            if salir:
                if posicion == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto