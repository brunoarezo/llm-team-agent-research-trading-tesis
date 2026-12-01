import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.0, 1.5, "float"),
    "min_amplitud_pips": (5.0, 60.0, "float"),
    "hold_max": (5, 60, "int"),
}

PIP_NZDUSD = 0.0001


def indicators(df_a, df_b, ventana, z_entrada, z_salida, min_amplitud_pips, hold_max):
    ratio = df_a["close"] / df_b["close"]
    media = ratio.rolling(window=ventana, min_periods=ventana).mean()
    std = ratio.rolling(window=ventana, min_periods=ventana).std()

    residuo = ratio - media
    z = residuo / std

    # Distancia absoluta del residuo expresada en pips de nzdusd:
    # se convierte la diferencia de ratio a unidades de precio
    # multiplicando por el close de nzdusd, y luego a pips.
    amplitud_pips = (residuo.abs() * df_b["close"]) / PIP_NZDUSD

    out = pd.DataFrame(
        {
            "ratio": ratio,
            "media": media,
            "std": std,
            "z": z,
            "amplitud_pips": amplitud_pips,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, min_amplitud_pips, hold_max):
    ind = indicators(df_a, df_b, ventana, z_entrada, z_salida, min_amplitud_pips, hold_max)

    z_vals = ind["z"].to_numpy()
    amp_vals = ind["amplitud_pips"].to_numpy()
    n = len(df_a)
    idx = df_a.index

    entradas_largo = [False] * n
    salidas_largo = [False] * n
    entradas_corto = [False] * n
    salidas_corto = [False] * n

    estado = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        ampi = amp_vals[i]
        valido = not (np.isnan(zi) or np.isnan(ampi))
        estado_previo = estado

        if estado_previo == 1:
            barras_en_pos += 1
            if valido and (zi >= -z_salida or barras_en_pos >= hold_max):
                salidas_largo[i] = True
                estado = 0
                barras_en_pos = 0
        elif estado_previo == -1:
            barras_en_pos += 1
            if valido and (zi <= z_salida or barras_en_pos >= hold_max):
                salidas_corto[i] = True
                estado = 0
                barras_en_pos = 0

        if estado_previo == 0 and valido:
            if zi < -z_entrada and ampi > min_amplitud_pips:
                entradas_largo[i] = True
                estado = 1
                barras_en_pos = 0
            elif zi > z_entrada and ampi > min_amplitud_pips:
                entradas_corto[i] = True
                estado = -1
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=idx, dtype=bool)
    salidas_largo = pd.Series(salidas_largo, index=idx, dtype=bool)
    entradas_corto = pd.Series(entradas_corto, index=idx, dtype=bool)
    salidas_corto = pd.Series(salidas_corto, index=idx, dtype=bool)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto