import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "hold_max": (5, 60, "int"),
    "vol_n": (50, 400, "int"),
}


def indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max, vol_n):
    close_a = df_a["close"]
    close_b = df_b["close"]

    idx = close_a.index.intersection(close_b.index)
    idx = idx.sort_values()

    log_a = np.log(close_a.loc[idx])
    log_b = np.log(close_b.loc[idx])

    s = log_a - log_b
    media = s.rolling(window=ventana, min_periods=ventana).mean()
    desv = s.rolling(window=ventana, min_periods=ventana).std()

    z = (s - media) / desv.replace(0.0, np.nan)

    vol_umbral = desv.rolling(window=vol_n, min_periods=vol_n).median()
    vol_suficiente = desv > vol_umbral

    out = pd.DataFrame(index=idx)
    out["spread"] = s
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["vol_umbral"] = vol_umbral
    out["vol_suficiente"] = vol_suficiente

    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, hold_max, vol_n):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max, vol_n)
    idx = ind.index

    z = ind["z"]
    vol_ok = ind["vol_suficiente"].fillna(False)
    valid = z.notna() & ind["desv"].notna() & ind["vol_umbral"].notna()

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = z.to_numpy()
    vol_ok_vals = vol_ok.to_numpy()
    valid_vals = valid.to_numpy()

    for i in range(len(idx)):
        zi = z_vals[i]
        ok = valid_vals[i]
        vok = vol_ok_vals[i]

        if posicion != 0:
            barras_en_pos += 1

        if posicion == 1:
            salir = False
            if ok and abs(zi) < exit_z:
                salir = True
            elif barras_en_pos >= hold_max:
                salir = True
            if salir:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

        elif posicion == -1:
            salir = False
            if ok and abs(zi) < exit_z:
                salir = True
            elif barras_en_pos >= hold_max:
                salir = True
            if salir:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

        if posicion == 0 and ok and vok:
            if zi < -entry_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zi > entry_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto