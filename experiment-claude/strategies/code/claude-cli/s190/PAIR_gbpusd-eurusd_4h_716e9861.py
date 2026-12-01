import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (60, 300, "int"),
    "entry_z": (1.0, 2.5, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "hold_max": (10, 90, "int"),
}


def _zscore(df_a, df_b, ventana):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = (log_a - log_b).reindex(df_a.index)

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std(ddof=0)

    z = (spread - media) / desv
    z = z.replace([np.inf, -np.inf], np.nan)

    return spread, media, desv, z


def indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max):
    spread, media, desv, z = _zscore(df_a, df_b, ventana)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media_spread"] = media
    out["desv_spread"] = desv
    out["z"] = z
    out["entry_z"] = entry_z
    out["exit_z"] = exit_z
    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, hold_max):
    _, _, _, z = _zscore(df_a, df_b, ventana)

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    z_vals = z.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            continue

        if posicion == 0:
            if zi < -entry_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zi > entry_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            salir = (abs(zi) < exit_z) or (barras_en_pos >= hold_max)
            if salir:
                if posicion == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto