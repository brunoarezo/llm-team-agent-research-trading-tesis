import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_n": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "z_stop": (3.0, 6.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, z_n, z_entry, z_exit, z_stop, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = (log_a - log_b).rename("spread")
    media = spread.rolling(window=z_n, min_periods=z_n).mean().rename("media")
    desviacion = spread.rolling(window=z_n, min_periods=z_n).std().rename("desviacion")
    zscore = ((spread - media) / desviacion).rename("zscore")

    banda_entry_sup = (media + z_entry * desviacion).rename("banda_entry_sup")
    banda_entry_inf = (media - z_entry * desviacion).rename("banda_entry_inf")
    banda_stop_sup = (media + z_stop * desviacion).rename("banda_stop_sup")
    banda_stop_inf = (media - z_stop * desviacion).rename("banda_stop_inf")

    out = pd.concat(
        [spread, media, desviacion, zscore,
         banda_entry_sup, banda_entry_inf, banda_stop_sup, banda_stop_inf],
        axis=1,
    )
    out.index = df_a.index
    return out


def generate_signals(df_a, df_b, z_n, z_entry, z_exit, z_stop, hold_max):
    ind = indicators(df_a, df_b, z_n, z_entry, z_exit, z_stop, hold_max)
    idx = ind.index
    n = len(idx)

    z_vals = ind["zscore"].to_numpy(dtype=float, copy=True)

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    state = 0          # 0 = plano, 1 = largo del spread, -1 = corto del spread
    bars_in_pos = 0

    for i in range(1, n):
        zi = z_vals[i]
        zp = z_vals[i - 1]

        if np.isnan(zi) or np.isnan(zp):
            continue

        # Gestion de la posicion abierta (si la hay)
        if state == 1:
            bars_in_pos += 1
            if (abs(zi) < z_exit) or (bars_in_pos >= hold_max) or (zi < -z_stop):
                salidas_largo[i] = True
                state = 0
                bars_in_pos = 0
        elif state == -1:
            bars_in_pos += 1
            if (abs(zi) < z_exit) or (bars_in_pos >= hold_max) or (zi > z_stop):
                salidas_corto[i] = True
                state = 0
                bars_in_pos = 0

        # Evaluacion de entrada solo si estamos planos tras la gestion anterior
        if state == 0:
            long_cross = (zi < -z_entry) and (zp >= -z_entry)
            short_cross = (zi > z_entry) and (zp <= z_entry)

            if long_cross:
                entradas_largo[i] = True
                state = 1
                bars_in_pos = 0
            elif short_cross:
                entradas_corto[i] = True
                state = -1
                bars_in_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=idx, name="entradas_largo")
    salidas_largo = pd.Series(salidas_largo, index=idx, name="salidas_largo")
    entradas_corto = pd.Series(entradas_corto, index=idx, name="entradas_corto")
    salidas_corto = pd.Series(salidas_corto, index=idx, name="salidas_corto")

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto