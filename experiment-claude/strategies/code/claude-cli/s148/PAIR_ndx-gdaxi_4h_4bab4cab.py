import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.0, 1.5, "float"),
    "hold_max": (10, 120, "int"),
    "amp_min": (0.001, 0.05, "float"),
}


def _log_ratio(df_a, df_b):
    idx = df_a.index.intersection(df_b.index).sort_values()
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]
    r = np.log(close_a) - np.log(close_b)
    return idx, r


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max, amp_min):
    idx, r = _log_ratio(df_a, df_b)
    media = r.rolling(window=ventana, min_periods=ventana).mean()
    desv = r.rolling(window=ventana, min_periods=ventana).std()
    z = (r - media) / desv

    out = pd.DataFrame(index=idx)
    out["r"] = r
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["amp_ok"] = desv > amp_min
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max, amp_min):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max, amp_min)
    idx = ind.index
    z_vals = ind["z"].to_numpy()
    amp_vals = ind["amp_ok"].to_numpy()
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        if np.isnan(zi):
            continue
        ai = bool(amp_vals[i])

        if position == 0:
            if zi < -umbral_z and ai:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif zi > umbral_z and ai:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if abs(zi) <= umbral_salida or bars_in_pos >= hold_max:
                salidas_largo.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if abs(zi) <= umbral_salida or bars_in_pos >= hold_max:
                salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto