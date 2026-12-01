import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_len": (30, 300, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.0, 1.5, "float"),
    "vol_min": (1.0, 15.0, "float"),
    "hold_max": (10, 100, "int"),
}

_COST_RT = 0.00025  # 2.5 bps combinado ida y vuelta (gdaxi 0.9 + uk100 1.6)


def indicators(df_a, df_b, z_len, z_entry, z_exit, vol_min, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_spread = np.log(close_a) - np.log(close_b)

    mean = log_spread.rolling(window=z_len, min_periods=z_len).mean()
    std = log_spread.rolling(window=z_len, min_periods=z_len).std()

    z = (log_spread - mean) / std

    # mínimo de las últimas 3 barras del z-score (incluye la actual, sin futuro)
    z_min3 = z.rolling(window=3, min_periods=3).min()

    out = pd.DataFrame(index=df_a.index)
    out["log_spread"] = log_spread
    out["mean"] = mean
    out["std"] = std
    out["z"] = z
    out["z_min3"] = z_min3
    out["vol_ratio"] = std / _COST_RT

    return out


def generate_signals(df_a, df_b, z_len, z_entry, z_exit, vol_min, hold_max):
    ind = indicators(df_a, df_b, z_len, z_entry, z_exit, vol_min, hold_max)

    z = ind["z"]
    z_min3 = ind["z_min3"]
    vol_ratio = ind["vol_ratio"]

    valid = z.notna() & z_min3.notna() & vol_ratio.notna()

    vol_ok = vol_ratio > vol_min

    # Entrada largo spread: z muy bajo (barato), vol suficiente, y no sigue
    # haciendo nuevo mínimo (la caída se frenó: z actual no es el mínimo de
    # las últimas 3 barras, o coincide pero ya no se profundiza).
    still_falling = z <= z_min3  # z actual es el mínimo de la ventana de 3 -> sigue cayendo
    entradas_largo = valid & vol_ok & (z < -z_entry) & (~still_falling)

    # Entrada corto spread: simétrico, z muy alto (caro)
    z_max3 = z.rolling(window=3, min_periods=3).max()
    still_rising = z >= z_max3
    entradas_corto = valid & vol_ok & (z > z_entry) & (~still_rising)

    # Asegurar exclusión mutua (no deberían solaparse por construcción, pero por seguridad)
    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    # Salidas por convergencia del z-score
    salidas_largo_conv = valid & (z > -z_exit)
    salidas_corto_conv = valid & (z < z_exit)

    # Salidas por tiempo máximo en la posición: se calcula contando barras
    # desde la última entrada de cada lado, de forma causal (sin mirar el futuro).
    n = len(z)
    bars_since_entry_long = np.full(n, np.nan)
    bars_since_entry_short = np.full(n, np.nan)

    last_entry_long = -1
    last_entry_short = -1
    entradas_largo_arr = entradas_largo.to_numpy()
    entradas_corto_arr = entradas_corto.to_numpy()

    for i in range(n):
        if entradas_largo_arr[i]:
            last_entry_long = i
        if entradas_corto_arr[i]:
            last_entry_short = i
        if last_entry_long >= 0:
            bars_since_entry_long[i] = i - last_entry_long
        if last_entry_short >= 0:
            bars_since_entry_short[i] = i - last_entry_short

    hold_exceeded_long = pd.Series(bars_since_entry_long >= hold_max, index=z.index)
    hold_exceeded_short = pd.Series(bars_since_entry_short >= hold_max, index=z.index)

    salidas_largo = (salidas_largo_conv | hold_exceeded_long) & valid
    salidas_corto = (salidas_corto_conv | hold_exceeded_short) & valid

    # Exclusión mutua final entre todas las señales de un mismo lado no aplica
    # (entrada/salida de un mismo lado no son excluyentes entre sí por contrato,
    # solo largo vs corto en la misma barra para ENTRADAS lo son, ya garantizado arriba).

    entradas_largo = entradas_largo.fillna(False).astype(bool)
    salidas_largo = salidas_largo.fillna(False).astype(bool)
    entradas_corto = entradas_corto.fillna(False).astype(bool)
    salidas_corto = salidas_corto.fillna(False).astype(bool)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto