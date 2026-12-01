import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (200, 400, "int"),
    "entry_z": (1.5, 3.5, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "hold_max": (10, 80, "int"),
}


def indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desv

    desv_mediana = desv.rolling(window=500, min_periods=ventana).median()
    vol_ok = desv > desv_mediana

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["desv_mediana"] = desv_mediana
    out["vol_ok"] = vol_ok
    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, hold_max):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max)

    z = ind["z"]
    z_prev = z.shift(1)
    vol_ok = ind["vol_ok"]
    vol_ok_prev = vol_ok.shift(1)

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z_prev.to_numpy()
    vol_vals = vol_ok_prev.to_numpy()

    pos = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    e_largo = np.zeros(n, dtype=bool)
    s_largo = np.zeros(n, dtype=bool)
    e_corto = np.zeros(n, dtype=bool)
    s_corto = np.zeros(n, dtype=bool)

    for i in range(n):
        zi = z_vals[i]
        voli = vol_vals[i]

        valido = not (math.isnan(zi) if zi is not None else True)
        if isinstance(zi, float) and math.isnan(zi):
            valido = False
        if isinstance(voli, float) and math.isnan(voli):
            voli = False

        if pos == 0:
            if valido and voli:
                if zi < -entry_z:
                    pos = 1
                    barras_en_pos = 0
                    e_largo[i] = True
                elif zi > entry_z:
                    pos = -1
                    barras_en_pos = 0
                    e_corto[i] = True
        else:
            barras_en_pos += 1
            salir = False
            if valido and abs(zi) < exit_z:
                salir = True
            if barras_en_pos >= hold_max:
                salir = True

            if salir:
                if pos == 1:
                    s_largo[i] = True
                else:
                    s_corto[i] = True
                pos = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(e_largo, index=idx)
    salidas_largo = pd.Series(s_largo, index=idx)
    entradas_corto = pd.Series(e_corto, index=idx)
    salidas_corto = pd.Series(s_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto