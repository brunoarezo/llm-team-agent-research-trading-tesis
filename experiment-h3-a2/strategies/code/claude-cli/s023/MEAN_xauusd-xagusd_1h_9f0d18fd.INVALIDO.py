import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "hold_max": (5, 100, "int"),
}


def _alinear(df_a, df_b):
    idx = df_a.index.intersection(df_b.index)
    idx = idx.sort_values()
    return df_a.loc[idx], df_b.loc[idx], idx


def indicators(df_a, df_b, ventana, umbral_z, hold_max):
    a, b, idx = _alinear(df_a, df_b)

    s = np.log(a["close"].astype(float)) - np.log(b["close"].astype(float))

    media_s = s.rolling(window=ventana, min_periods=ventana).mean()
    d = s - media_s

    diffs = s.diff()
    sigma = diffs.rolling(window=ventana, min_periods=ventana).std(ddof=1) * math.sqrt(ventana)

    z = d / sigma

    out = pd.DataFrame(index=idx)
    out["spread"] = s
    out["media_spread"] = media_s
    out["desvio"] = d
    out["sigma_spread"] = sigma
    out["z_score"] = z
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, hold_max):
    a, b, idx = _alinear(df_a, df_b)
    ind = indicators(df_a, df_b, ventana, umbral_z, hold_max)

    z = ind["z_score"]
    d = ind["desvio"]
    z_prev = z.shift(1)

    hora = pd.Series(idx.hour, index=idx)
    liquidez_ok = ~((hora >= 22) | (hora < 1))

    entra_largo_raw = ((z < -umbral_z) & (z_prev >= -umbral_z) & liquidez_ok).fillna(False)
    entra_corto_raw = ((z > umbral_z) & (z_prev <= umbral_z) & liquidez_ok).fillna(False)

    n = len(idx)
    d_vals = d.to_numpy()
    entra_largo_vals = entra_largo_raw.to_numpy()
    entra_corto_vals = entra_corto_raw.to_numpy()

    ent_largo = np.zeros(n, dtype=bool)
    sal_largo = np.zeros(n, dtype=bool)
    ent_corto = np.zeros(n, dtype=bool)
    sal_corto = np.zeros(n, dtype=bool)

    state = 0  # 0 = sin posicion, 1 = largo el spread, -1 = corto el spread
    entry_bar = -1

    for i in range(n):
        dv = d_vals[i]
        if state == 0:
            if entra_largo_vals[i]:
                state = 1
                entry_bar = i
                ent_largo[i] = True
            elif entra_corto_vals[i]:
                state = -1
                entry_bar = i
                ent_corto[i] = True
        else:
            bars_held = i - entry_bar
            if np.isnan(dv):
                cond_reversion = False
            elif state == 1:
                cond_reversion = dv >= 0.0
            else:
                cond_reversion = dv <= 0.0

            cond_hold = bars_held >= hold_max

            if cond_reversion or cond_hold:
                if state == 1:
                    sal_largo[i] = True
                else:
                    sal_corto[i] = True
                state = 0
                entry_bar = -1

    entradas_largo = pd.Series(ent_largo, index=idx)
    salidas_largo = pd.Series(sal_largo, index=idx)
    entradas_corto = pd.Series(ent_corto, index=idx)
    salidas_corto = pd.Series(sal_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto