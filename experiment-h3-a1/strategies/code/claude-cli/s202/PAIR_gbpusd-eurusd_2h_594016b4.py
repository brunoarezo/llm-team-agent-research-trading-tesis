import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "disp_min": (0.0005, 0.01, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana, z_entry, z_exit, disp_min, hold_max):
    # df_a = gbpusd, df_b = eurusd
    ratio = df_a["close"] / df_b["close"]
    media = ratio.rolling(window=ventana, min_periods=ventana).mean()
    desv = ratio.rolling(window=ventana, min_periods=ventana).std()
    z = (ratio - media) / desv
    disp_rel = desv / media

    out = pd.DataFrame(index=df_a.index)
    out["ratio"] = ratio
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["disp_rel"] = disp_rel
    return out


def generate_signals(df_a, df_b, ventana, z_entry, z_exit, disp_min, hold_max):
    ind = indicators(df_a, df_b, ventana, z_entry, z_exit, disp_min, hold_max)
    z = ind["z"]
    disp_rel = ind["disp_rel"]

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    posicion = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    barras_en_pos = 0

    for i in range(n):
        zi = z.iloc[i]
        di = disp_rel.iloc[i]

        if pd.isna(zi) or pd.isna(di):
            continue

        if posicion == 0:
            if zi < -z_entry and di > disp_min:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zi > z_entry and di > disp_min:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0

        elif posicion == 1:
            barras_en_pos += 1
            if abs(zi) < z_exit or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

        elif posicion == -1:
            barras_en_pos += 1
            if abs(zi) < z_exit or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto