import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_mean": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.0, 1.5, "float"),
    "z_stop": (2.5, 5.0, "float"),
    "hold_max": (5, 80, "int"),
}


def indicators(df_a, df_b, n_mean, z_in, z_out, z_stop, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    r = np.log(close_a) - np.log(close_b)
    media = r.rolling(window=n_mean, min_periods=n_mean).mean()
    desvest = r.rolling(window=n_mean, min_periods=n_mean).std()

    z = (r - media) / desvest.replace(0, np.nan)

    media_prev = media.shift(n_mean)
    drift = (media - media_prev).abs() / desvest.replace(0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["r"] = r
    out["media"] = media
    out["desvest"] = desvest
    out["z"] = z
    out["drift"] = drift

    return out


def generate_signals(df_a, df_b, n_mean, z_in, z_out, z_stop, hold_max):
    ind = indicators(df_a, df_b, n_mean, z_in, z_out, z_stop, hold_max)
    z = ind["z"]
    drift = ind["drift"]

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    drift_max = 1.0  # control de deriva fijo en unidades de desvest; no es parámetro libre porque no se optimiza

    z_vals = z.to_numpy()
    drift_vals = drift.to_numpy()

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    ent_l = np.zeros(n, dtype=bool)
    sal_l = np.zeros(n, dtype=bool)
    ent_c = np.zeros(n, dtype=bool)
    sal_c = np.zeros(n, dtype=bool)

    for i in range(n):
        zv = z_vals[i]
        dv = drift_vals[i]

        if math.isnan(zv):
            if position != 0:
                bars_in_pos += 1
            continue

        drift_ok = (not math.isnan(dv)) and (dv <= drift_max)

        if position == 0:
            if zv < -z_in and drift_ok:
                ent_l[i] = True
                position = 1
                bars_in_pos = 0
            elif zv > z_in and drift_ok:
                ent_c[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if zv > -z_out or zv < -z_stop or bars_in_pos >= hold_max:
                sal_l[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if zv < z_out or zv > z_stop or bars_in_pos >= hold_max:
                sal_c[i] = True
                position = 0
                bars_in_pos = 0

    entradas_largo = pd.Series(ent_l, index=idx)
    salidas_largo = pd.Series(sal_l, index=idx)
    entradas_corto = pd.Series(ent_c, index=idx)
    salidas_corto = pd.Series(sal_c, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto