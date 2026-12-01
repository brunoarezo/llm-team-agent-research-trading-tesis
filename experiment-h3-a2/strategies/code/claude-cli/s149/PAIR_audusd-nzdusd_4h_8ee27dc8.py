import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.5, "float"),
    "act_mult": (1.2, 4.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana, entry_z, exit_z, act_mult, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]
    vol_a = df_a["volume"]
    vol_b = df_b["volume"]

    s = np.log(close_a) - np.log(close_b)
    media = s.rolling(ventana, min_periods=ventana).mean()
    desv = s.rolling(ventana, min_periods=ventana).std()
    z = (s - media) / desv.replace(0, np.nan)

    vol_a_media = vol_a.rolling(ventana, min_periods=ventana).mean()
    vol_b_media = vol_b.rolling(ventana, min_periods=ventana).mean()

    explosion_a = vol_a > (act_mult * vol_a_media)
    explosion_b = vol_b > (act_mult * vol_b_media)

    asimetria = explosion_a ^ explosion_b

    out = pd.DataFrame(index=s.index)
    out["s"] = s
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["vol_a_media"] = vol_a_media
    out["vol_b_media"] = vol_b_media
    out["explosion_a"] = explosion_a
    out["explosion_b"] = explosion_b
    out["asimetria"] = asimetria
    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, act_mult, hold_max):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, act_mult, hold_max)
    z = ind["z"]
    asimetria = ind["asimetria"]
    n = len(z)

    idx = z.index
    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    asim_vals = asimetria.to_numpy()

    entradas_largo_arr = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)
    entradas_corto_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plana, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        asi = asim_vals[i]

        if not np.isfinite(zi):
            posicion = 0
            barras_en_pos = 0
            continue

        if posicion == 0:
            if zi < -entry_z and asi:
                entradas_largo_arr[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zi > entry_z and asi:
                entradas_corto_arr[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if abs(zi) < exit_z or barras_en_pos >= hold_max:
                salidas_largo_arr[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if abs(zi) < exit_z or barras_en_pos >= hold_max:
                salidas_corto_arr[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo_arr, index=idx)
    salidas_largo = pd.Series(salidas_largo_arr, index=idx)
    entradas_corto = pd.Series(entradas_corto_arr, index=idx)
    salidas_corto = pd.Series(salidas_corto_arr, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto