import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (100, 400, "int"),
    "lookback_ret": (5, 40, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "hold_max": (10, 80, "int"),
}


def indicators(df_a, df_b, lookback, lookback_ret, entry_z, exit_z, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    ratio = log_a - log_b
    media = ratio.rolling(lookback, min_periods=lookback).mean()
    std = ratio.rolling(lookback, min_periods=lookback).std()
    z = (ratio - media) / std

    ret_a = log_a.diff(lookback_ret)
    ret_b = log_b.diff(lookback_ret)

    # componente idiosincrático de cada pata frente al spread
    diff_ret = ret_a - ret_b

    out = pd.DataFrame(index=df_a.index)
    out["ratio"] = ratio
    out["media"] = media
    out["std"] = std
    out["z"] = z
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["diff_ret"] = diff_ret
    return out


def generate_signals(df_a, df_b, lookback, lookback_ret, entry_z, exit_z, hold_max):
    ind = indicators(df_a, df_b, lookback, lookback_ret, entry_z, exit_z, hold_max)

    z = ind["z"]
    ret_a = ind["ret_a"]
    ret_b = ind["ret_b"]

    valid = z.notna() & ret_a.notna() & ret_b.notna()

    # Spread barato: z muy negativo, y la caída la causa la pata AUD
    # (ret_a más negativo que ret_b), no una subida generalizada del yen.
    barato = valid & (z < -entry_z) & (ret_a < ret_b)

    # Spread caro: z muy positivo, y la subida la causa la pata AUD
    # (ret_a supera a ret_b), simétrico al caso anterior.
    caro = valid & (z > entry_z) & (ret_a > ret_b)

    entradas_largo = barato & (~barato.shift(1).fillna(False))
    entradas_corto = caro & (~caro.shift(1).fillna(False))

    # asegurar exclusión mutua estricta en la misma barra
    conflicto = entradas_largo & entradas_corto
    if conflicto.any():
        entradas_largo = entradas_largo & (~conflicto)
        entradas_corto = entradas_corto & (~conflicto)

    n = len(df_a)
    idx = df_a.index

    salidas_largo = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    pos_state = 0  # 0 = flat, 1 = largo, -1 = corto
    bars_in_pos = 0

    z_vals = z.values
    el_vals = entradas_largo.values
    ec_vals = entradas_corto.values
    sl_vals = np.zeros(n, dtype=bool)
    sc_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        zi = z_vals[i]

        if pos_state == 1:
            bars_in_pos += 1
            salir = (not math.isnan(zi) and abs(zi) < exit_z) or (bars_in_pos >= hold_max)
            if salir:
                sl_vals[i] = True
                pos_state = 0
                bars_in_pos = 0
        elif pos_state == -1:
            bars_in_pos += 1
            salir = (not math.isnan(zi) and abs(zi) < exit_z) or (bars_in_pos >= hold_max)
            if salir:
                sc_vals[i] = True
                pos_state = 0
                bars_in_pos = 0

        if pos_state == 0:
            if el_vals[i]:
                pos_state = 1
                bars_in_pos = 0
            elif ec_vals[i]:
                pos_state = -1
                bars_in_pos = 0

    salidas_largo = pd.Series(sl_vals, index=idx)
    salidas_corto = pd.Series(sc_vals, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto