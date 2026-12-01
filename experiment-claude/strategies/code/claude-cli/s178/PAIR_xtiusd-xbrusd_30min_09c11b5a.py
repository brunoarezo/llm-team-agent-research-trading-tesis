import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (10, 120, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "mult_tics": (1.0, 5.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana, z_entry, mult_tics, hold_max):
    idx = df_a.index
    close_b = df_b["close"].reindex(idx).ffill()
    vol_b = df_b["volume"].reindex(idx).ffill()

    log_spread = np.log(df_a["close"] / close_b)
    media = log_spread.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = log_spread.rolling(window=ventana, min_periods=ventana).std()
    zscore = (log_spread - media) / desviacion.replace(0.0, np.nan)

    tics_totales = df_a["volume"] + vol_b
    tics_mediana = tics_totales.rolling(window=ventana, min_periods=ventana).median()
    ratio_tics = tics_totales / tics_mediana.replace(0.0, np.nan)

    out = pd.DataFrame(index=idx)
    out["log_spread"] = log_spread
    out["media"] = media
    out["desviacion"] = desviacion
    out["zscore"] = zscore
    out["tics_totales"] = tics_totales
    out["tics_mediana"] = tics_mediana
    out["ratio_tics"] = ratio_tics
    return out


def generate_signals(df_a, df_b, ventana, z_entry, mult_tics, hold_max):
    ind = indicators(df_a, df_b, ventana, z_entry, mult_tics, hold_max)
    z = ind["zscore"].to_numpy()
    ratio_tics = ind["ratio_tics"].to_numpy()
    n = len(z)

    cond_largo_raw = (z < -z_entry) & (ratio_tics > mult_tics)
    cond_corto_raw = (z > z_entry) & (ratio_tics > mult_tics)
    cond_largo_raw = np.where(np.isnan(z) | np.isnan(ratio_tics), False, cond_largo_raw)
    cond_corto_raw = np.where(np.isnan(z) | np.isnan(ratio_tics), False, cond_corto_raw)

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    pos = 0
    entry_idx = -1

    for t in range(n):
        zt = z[t]

        if pos == 0:
            if cond_largo_raw[t]:
                entradas_largo[t] = True
                pos = 1
                entry_idx = t
            elif cond_corto_raw[t]:
                entradas_corto[t] = True
                pos = -1
                entry_idx = t

        elif pos == 1:
            if math.isnan(zt):
                continue
            cruzo_cero = zt >= 0.0
            expiro = (t - entry_idx) >= hold_max
            if cruzo_cero or expiro:
                salidas_largo[t] = True
                pos = 0
                entry_idx = -1

        elif pos == -1:
            if math.isnan(zt):
                continue
            cruzo_cero = zt <= 0.0
            expiro = (t - entry_idx) >= hold_max
            if cruzo_cero or expiro:
                salidas_corto[t] = True
                pos = 0
                entry_idx = -1

    idx = df_a.index
    return (
        pd.Series(entradas_largo, index=idx),
        pd.Series(salidas_largo, index=idx),
        pd.Series(entradas_corto, index=idx),
        pd.Series(salidas_corto, index=idx),
    )