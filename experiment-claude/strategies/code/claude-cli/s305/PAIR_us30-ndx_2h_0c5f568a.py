import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "z_stop": (3.0, 6.0, "float"),
    "hold_max": (10, 100, "int"),
}


def _normalized_return(close, lookback):
    log_close = np.log(close)
    ret_log = log_close.diff()
    cum_ret = log_close - log_close.shift(lookback)
    std = ret_log.rolling(lookback).std()
    denom = std * np.sqrt(lookback)
    s = cum_ret / denom.replace(0.0, np.nan)
    return s


def indicators(df_a, df_b, lookback, z_entrada, z_salida, z_stop, hold_max):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    s_a = _normalized_return(close_a, lookback)
    s_b = _normalized_return(close_b, lookback)

    d = s_a - s_b

    out = pd.DataFrame(index=idx)
    out["s_a"] = s_a
    out["s_b"] = s_b
    out["d"] = d
    out["z_entrada"] = z_entrada
    out["z_salida"] = z_salida
    out["z_stop"] = z_stop
    return out


def generate_signals(df_a, df_b, lookback, z_entrada, z_salida, z_stop, hold_max):
    ind = indicators(df_a, df_b, lookback, z_entrada, z_salida, z_stop, hold_max)
    idx = ind.index
    d = ind["d"]

    n = len(idx)
    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    d_vals = d.values

    for i in range(n):
        di = d_vals[i]

        if np.isnan(di):
            if posicion != 0:
                barras_en_posicion += 1
            continue

        if posicion == 0:
            if di < -z_entrada:
                posicion = 1
                barras_en_posicion = 0
                entradas_largo.iloc[i] = True
            elif di > z_entrada:
                posicion = -1
                barras_en_posicion = 0
                entradas_corto.iloc[i] = True
        else:
            barras_en_posicion += 1
            salir = False

            if abs(di) < z_salida:
                salir = True
            elif abs(di) > z_stop:
                salir = True
            elif barras_en_posicion >= hold_max:
                salir = True

            if salir:
                if posicion == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto