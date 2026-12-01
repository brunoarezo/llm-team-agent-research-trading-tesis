import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "vol_max": (1.2, 3.0, "float"),
    "hold_max": (10, 200, "int"),
}


def indicators(df_a, df_b, ventana, entry_z, exit_z, vol_max, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()
    z = (spread - media) / desv

    ret_a = log_a.diff()
    vol_corta = ret_a.rolling(window=24, min_periods=24).std()
    vol_base = vol_corta.rolling(window=250, min_periods=250).median()
    vol_rel = vol_corta / vol_base

    stop_z = 3.5

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["vol_corta"] = vol_corta
    out["vol_base"] = vol_base
    out["vol_rel"] = vol_rel
    out["entry_z"] = entry_z
    out["exit_z"] = exit_z
    out["vol_max"] = vol_max
    out["stop_z"] = stop_z

    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, vol_max, hold_max):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, vol_max, hold_max)
    z = ind["z"]
    vol_rel = ind["vol_rel"]
    stop_z = 3.5

    n = len(df_a)
    idx = df_a.index

    valid = z.notna() & vol_rel.notna()

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.values
    vol_vals = vol_rel.values
    valid_vals = valid.values

    posicion = 0  # 0: plano, 1: largo spread, -1: corto spread
    barras_en_pos = 0

    for i in range(n):
        if not valid_vals[i]:
            continue

        zi = z_vals[i]
        vi = vol_vals[i]

        if posicion == 0:
            regimen_ok = vi < vol_max
            if regimen_ok and zi < -entry_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif regimen_ok and zi > entry_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if abs(zi) < exit_z or barras_en_pos >= hold_max or abs(zi) > stop_z:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if abs(zi) < exit_z or barras_en_pos >= hold_max or abs(zi) > stop_z:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto