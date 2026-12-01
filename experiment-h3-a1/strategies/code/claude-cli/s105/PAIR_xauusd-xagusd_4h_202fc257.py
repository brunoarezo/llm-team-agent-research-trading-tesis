import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "vol_mult": (1.0, 2.5, "float"),
    "hold_max": (10, 120, "int"),
}


def indicators(df_a, df_b, ventana, entry_z, exit_z, vol_mult, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    r = np.log(close_a) - np.log(close_b)
    media = r.rolling(ventana).mean()
    desv = r.rolling(ventana).std()
    z = (r - media) / desv

    r_ret = r.diff()
    vol_n = max(ventana // 4, 2)
    vol_local = r_ret.rolling(vol_n).std()
    vol_mediana = vol_local.rolling(250, min_periods=vol_n).median()
    regimen_alto = vol_local > (vol_mediana * vol_mult)

    out = pd.DataFrame(index=df_a.index)
    out["r"] = r
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["vol_local"] = vol_local
    out["vol_mediana"] = vol_mediana
    out["regimen_alto"] = regimen_alto
    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, vol_mult, hold_max):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, vol_mult, hold_max)
    z = ind["z"]
    regimen_alto = ind["regimen_alto"].fillna(False)

    n = len(z)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_vals = z.to_numpy()
    reg_vals = regimen_alto.to_numpy()

    entradas_largo_np = np.zeros(n, dtype=bool)
    salidas_largo_np = np.zeros(n, dtype=bool)
    entradas_corto_np = np.zeros(n, dtype=bool)
    salidas_corto_np = np.zeros(n, dtype=bool)

    posicion = 0  # 0: plano, 1: largo spread, -1: corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        regi = reg_vals[i]

        if np.isnan(zi):
            continue

        if posicion == 0:
            if regi and zi < -entry_z:
                entradas_largo_np[i] = True
                posicion = 1
                barras_en_pos = 0
            elif regi and zi > entry_z:
                entradas_corto_np[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if abs(zi) < exit_z or barras_en_pos >= hold_max:
                salidas_largo_np[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if abs(zi) < exit_z or barras_en_pos >= hold_max:
                salidas_corto_np[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo_np, index=df_a.index)
    salidas_largo = pd.Series(salidas_largo_np, index=df_a.index)
    entradas_corto = pd.Series(entradas_corto_np, index=df_a.index)
    salidas_corto = pd.Series(salidas_corto_np, index=df_a.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto