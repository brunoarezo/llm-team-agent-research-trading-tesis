import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (10, 80, "int"),
    "norm_n": (20, 150, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.5, "float"),
    "hold_max": (10, 120, "int"),
}


def _spread(df_a, df_b, ventana):
    close_a = df_a["close"]
    close_b = df_b["close"]

    r1 = close_a / close_a.shift(ventana) - 1.0
    inv_b = 1.0 / close_b
    r2 = inv_b / inv_b.shift(ventana) - 1.0

    spread = r1 - r2
    return spread


def indicators(df_a, df_b, ventana, norm_n, z_entrada, z_salida, hold_max):
    spread = _spread(df_a, df_b, ventana)

    media = spread.rolling(norm_n).mean()
    desv = spread.rolling(norm_n).std()
    desv = desv.replace(0.0, np.nan)

    z = (spread - media) / desv

    out = pd.DataFrame(index=df_a.index)
    out["r1"] = df_a["close"] / df_a["close"].shift(ventana) - 1.0
    out["r2"] = (1.0 / df_b["close"]) / (1.0 / df_b["close"]).shift(ventana) - 1.0
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ventana, norm_n, z_entrada, z_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, norm_n, z_entrada, z_salida, hold_max)
    z = ind["z"]

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()

    estado = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            barras_en_pos = barras_en_pos + 1 if estado != 0 else 0
            continue

        if estado == 0:
            if zi < -z_entrada:
                entradas_largo.iloc[i] = True
                estado = 1
                barras_en_pos = 0
            elif zi > z_entrada:
                entradas_corto.iloc[i] = True
                estado = -1
                barras_en_pos = 0
        elif estado == 1:
            barras_en_pos += 1
            if zi >= z_salida or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                estado = 0
                barras_en_pos = 0
        elif estado == -1:
            barras_en_pos += 1
            if zi <= -z_salida or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                estado = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto