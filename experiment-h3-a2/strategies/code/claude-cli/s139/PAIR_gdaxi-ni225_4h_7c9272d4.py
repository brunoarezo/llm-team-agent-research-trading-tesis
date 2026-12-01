import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (60, 200, "int"),
    "entry_z": (1.2, 3.0, "float"),
    "exit_z": (0.1, 1.2, "float"),
    "vol_min": (0.001, 0.02, "float"),
    "hold_max": (10, 90, "int"),
}


def indicators(df_a, df_b, ventana, entry_z, exit_z, vol_min, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a) - np.log(close_b)
    media = log_ratio.rolling(ventana, min_periods=ventana).mean()
    desv = log_ratio.rolling(ventana, min_periods=ventana).std()

    z = (log_ratio - media) / desv

    out = pd.DataFrame(index=log_ratio.index)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["vol_ok"] = desv > vol_min

    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, vol_min, hold_max):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, vol_min, hold_max)
    z = ind["z"]
    vol_ok = ind["vol_ok"]

    n = len(z)
    idx = z.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_prev = z.shift(1)

    cruza_abajo_entry = (z_prev >= -entry_z) & (z < -entry_z)
    cruza_arriba_entry = (z_prev <= entry_z) & (z > entry_z)

    valido = z.notna() & z_prev.notna() & vol_ok

    cruza_abajo_entry = cruza_abajo_entry & valido
    cruza_arriba_entry = cruza_arriba_entry & valido

    # Simulación secuencial de estado para gestionar salidas por reversión
    # a la media (exit_z) o por tiempo máximo en posición (hold_max),
    # y garantizar exclusividad entre las cuatro señales.
    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    z_vals = z.values
    entry_up = cruza_arriba_entry.values
    entry_dn = cruza_abajo_entry.values

    el = np.zeros(n, dtype=bool)
    sl = np.zeros(n, dtype=bool)
    ec = np.zeros(n, dtype=bool)
    sc = np.zeros(n, dtype=bool)

    for i in range(n):
        zi = z_vals[i]

        if position == 1:
            bars_in_pos += 1
            zi_valid = not math.isnan(zi)
            revertido = zi_valid and (zi >= -exit_z)
            tiempo_agotado = bars_in_pos >= hold_max
            if revertido or tiempo_agotado:
                sl[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            zi_valid = not math.isnan(zi)
            revertido = zi_valid and (zi <= exit_z)
            tiempo_agotado = bars_in_pos >= hold_max
            if revertido or tiempo_agotado:
                sc[i] = True
                position = 0
                bars_in_pos = 0

        if position == 0:
            if entry_dn[i]:
                el[i] = True
                position = 1
                bars_in_pos = 0
            elif entry_up[i]:
                ec[i] = True
                position = -1
                bars_in_pos = 0

    entradas_largo = pd.Series(el, index=idx)
    salidas_largo = pd.Series(sl, index=idx)
    entradas_corto = pd.Series(ec, index=idx)
    salidas_corto = pd.Series(sc, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto