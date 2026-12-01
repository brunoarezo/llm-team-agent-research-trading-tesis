import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (10, 60, "int"),
    "z_in": (1.0, 3.0, "float"),
    "v_min": (0.02, 0.5, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df_a, df_b, ventana, z_in, v_min, hold_max):
    # Alinea ambos marcos por índice común (barras cerradas de 4h)
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a["close"].loc[idx]
    close_b = df_b["close"].loc[idx]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    # Spread en log-precio: s = log(audusd) - log(nzdusd)
    s = log_a - log_b

    spread_mean = s.rolling(window=ventana, min_periods=ventana).mean()
    spread_std = s.rolling(window=ventana, min_periods=ventana).std()
    z = (s - spread_mean) / spread_std.replace(0.0, np.nan)

    # Volatilidad realizada de cada pata sobre retornos log, misma ventana
    ret_a = log_a.diff()
    ret_b = log_b.diff()
    vol_a = ret_a.rolling(window=ventana, min_periods=ventana).std()
    vol_b = ret_b.rolling(window=ventana, min_periods=ventana).std()

    vol_ratio = vol_a / vol_b.replace(0.0, np.nan)
    log_vol_ratio = np.log(vol_ratio.replace(0.0, np.nan))

    # Filtro de desacople: una pata se mueve mucho más que la otra
    vol_ok = log_vol_ratio.abs() > v_min

    out = pd.DataFrame(index=idx)
    out["s"] = s
    out["spread_mean"] = spread_mean
    out["spread_std"] = spread_std
    out["z"] = z
    out["vol_a"] = vol_a
    out["vol_b"] = vol_b
    out["vol_ratio"] = vol_ratio
    out["log_vol_ratio"] = log_vol_ratio
    out["vol_ok"] = vol_ok
    return out


def generate_signals(df_a, df_b, ventana, z_in, v_min, hold_max):
    ind = indicators(df_a, df_b, ventana, z_in, v_min, hold_max)
    idx = ind.index

    z_vals = ind["z"].values
    vol_ok_vals = ind["vol_ok"].values

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    n = len(idx)
    for i in range(n):
        zi = z_vals[i]
        if math.isnan(zi):
            continue
        voki = bool(vol_ok_vals[i]) if not pd.isna(vol_ok_vals[i]) else False

        if position == 0:
            # Spread barato + desacople de volatilidad -> largo spread
            if zi < -z_in and voki:
                entradas_largo.iat[i] = True
                position = 1
                bars_in_pos = 0
            # Spread caro + desacople de volatilidad -> corto spread
            elif zi > z_in and voki:
                entradas_corto.iat[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if zi >= 0.0 or bars_in_pos >= hold_max:
                salidas_largo.iat[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if zi <= 0.0 or bars_in_pos >= hold_max:
                salidas_corto.iat[i] = True
                position = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto