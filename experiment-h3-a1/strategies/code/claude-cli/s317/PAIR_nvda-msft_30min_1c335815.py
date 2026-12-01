import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_z": (20, 200, "int"),
    "k_ent": (1.0, 3.0, "float"),
    "k_sal": (0.1, 1.0, "float"),
    "k_stop": (2.5, 5.0, "float"),
    "hold_max": (5, 60, "int"),
}


def _session_mask(index):
    # Excluye las primeras 30 min de sesión (primeras 1 barra de 30min tras la apertura de las 9:30)
    minutos = index.hour * 60 + index.minute
    return minutos > (9 * 60 + 30)


def indicators(df_a, df_b, n_z, k_ent, k_sal, k_stop, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a) - np.log(close_b)
    media = log_ratio.rolling(window=n_z, min_periods=n_z).mean()
    desv = log_ratio.rolling(window=n_z, min_periods=n_z).std()
    z = (log_ratio - media) / desv

    valid_session = pd.Series(_session_mask(log_ratio.index), index=log_ratio.index)
    z = z.where(valid_session)

    out = pd.DataFrame(index=log_ratio.index)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    return out


def generate_signals(df_a, df_b, n_z, k_ent, k_sal, k_stop, hold_max):
    ind = indicators(df_a, df_b, n_z, k_ent, k_sal, k_stop, hold_max)
    z = ind["z"]
    idx = z.index
    n = len(z)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()

    posicion = 0  # 0 = flat, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]

        if math.isnan(zi):
            if posicion == 1:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
            elif posicion == -1:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
            continue

        if posicion == 0:
            if zi <= -k_ent:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 1
            elif zi >= k_ent:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 1
        elif posicion == 1:
            barras_en_pos += 1
            if abs(zi) < k_sal or zi <= -k_stop or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if abs(zi) < k_sal or zi >= k_stop or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto