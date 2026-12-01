import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.5, "float"),
    "imb_min": (0.2, 2.0, "float"),
    "hold_max": (5, 120, "int"),
}


def indicators(df_a, df_b, ventana, z_in, z_out, imb_min, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    spread = log_a - log_b

    media = spread.rolling(ventana, min_periods=ventana).mean()
    desv = spread.rolling(ventana, min_periods=ventana).std()

    z = (spread - media) / desv

    vol_a = df_a["volume"]
    vol_b = df_b["volume"]

    media_vol_a = vol_a.rolling(ventana, min_periods=ventana).mean()
    media_vol_b = vol_b.rolling(ventana, min_periods=ventana).mean()

    act_a = vol_a / media_vol_a
    act_b = vol_b / media_vol_b

    imb = (act_a - act_b).abs()

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["act_a"] = act_a
    out["act_b"] = act_b
    out["imb"] = imb

    return out


def generate_signals(df_a, df_b, ventana, z_in, z_out, imb_min, hold_max):
    ind = indicators(df_a, df_b, ventana, z_in, z_out, imb_min, hold_max)
    z = ind["z"]
    imb = ind["imb"]

    valid = z.notna() & imb.notna()

    barato = valid & (z <= -z_in) & (imb >= imb_min)
    caro = valid & (z >= z_in) & (imb >= imb_min)

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_extremo = z_in + 2.0

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = z.values
    barato_vals = barato.values
    caro_vals = caro.values

    for i in range(n):
        zi = z_vals[i]
        z_valida = not math.isnan(zi) if zi is not None else False
        z_valida = valid.iloc[i]

        if posicion == 0:
            if barato_vals[i]:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif caro_vals[i]:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            salir = False
            if z_valida:
                if abs(zi) <= z_out:
                    salir = True
                elif zi <= -z_extremo:
                    salir = True
            if barras_en_pos >= hold_max:
                salir = True
            if salir:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            salir = False
            if z_valida:
                if abs(zi) <= z_out:
                    salir = True
                elif zi >= z_extremo:
                    salir = True
            if barras_en_pos >= hold_max:
                salir = True
            if salir:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto