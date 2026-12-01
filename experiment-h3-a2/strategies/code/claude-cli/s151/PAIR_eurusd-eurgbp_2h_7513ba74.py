import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.0, 1.5, "float"),
    "amp_min": (0.2, 3.0, "float"),
    "hold_max": (5, 120, "int"),
}


def indicators(df_a, df_b, ventana, z_entry, z_exit, amp_min, hold_max):
    log_ratio = np.log(df_a["close"] / df_b["close"])
    media = log_ratio.rolling(window=ventana, min_periods=ventana).mean()
    desv = log_ratio.rolling(window=ventana, min_periods=ventana).std(ddof=0)
    zscore = (log_ratio - media) / desv

    roll_max = zscore.rolling(window=20, min_periods=20).max()
    roll_min = zscore.rolling(window=20, min_periods=20).min()
    amplitud_20 = roll_max - roll_min

    out = pd.DataFrame(
        {
            "log_ratio": log_ratio,
            "media": media,
            "desv": desv,
            "zscore": zscore,
            "amplitud_20": amplitud_20,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, z_entry, z_exit, amp_min, hold_max):
    ind = indicators(df_a, df_b, ventana, z_entry, z_exit, amp_min, hold_max)
    z = ind["zscore"]
    amp = ind["amplitud_20"]
    n = len(z)

    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    z_vals = z.to_numpy()
    amp_vals = amp.to_numpy()

    posicion = 0
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]
        ai = amp_vals[i]

        if np.isnan(zi) or np.isnan(ai):
            continue

        if posicion == 0:
            if zi < -z_entry and ai >= amp_min:
                entradas_largo.iat[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif zi > z_entry and ai >= amp_min:
                entradas_corto.iat[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if zi >= -z_exit or barras_en_posicion >= hold_max:
                salidas_largo.iat[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if zi <= z_exit or barras_en_posicion >= hold_max:
                salidas_corto.iat[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto