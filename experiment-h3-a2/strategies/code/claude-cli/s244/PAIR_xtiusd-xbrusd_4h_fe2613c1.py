import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (30, 150, "int"),
    "coh_n": (2, 15, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "hold_max": (6, 60, "int"),
}


def indicators(df_a, df_b, ventana, coh_n, z_entry, z_exit, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a) - np.log(close_b)

    media = log_ratio.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = log_ratio.rolling(window=ventana, min_periods=ventana).std(ddof=0)

    z = (log_ratio - media) / desviacion.replace(0.0, np.nan)

    ret_a = close_a.pct_change(periods=coh_n)
    ret_b = close_b.pct_change(periods=coh_n)

    signo_a = np.sign(ret_a)
    signo_b = np.sign(ret_b)
    coherencia = (signo_a == signo_b) & (signo_a != 0) & (signo_b != 0)

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["desviacion"] = desviacion
    out["z"] = z
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["coherencia"] = coherencia
    return out


def generate_signals(df_a, df_b, ventana, coh_n, z_entry, z_exit, hold_max):
    ind = indicators(df_a, df_b, ventana, coh_n, z_entry, z_exit, hold_max)
    z = ind["z"]
    coherencia = ind["coherencia"]

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    coh_vals = coherencia.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]
        cohi = coh_vals[i]

        if np.isnan(zi):
            barras_en_posicion = barras_en_posicion + 1 if posicion != 0 else 0
            continue

        if posicion == 0:
            if cohi and zi < -z_entry:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif cohi and zi > z_entry:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if abs(zi) < z_exit or barras_en_posicion >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if abs(zi) < z_exit or barras_en_posicion >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto