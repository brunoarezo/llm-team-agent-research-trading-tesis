import pandas as pd
import numpy as np


PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "hold_max": (5, 60, "int"),
    "hora_ini": (0, 23, "int"),
    "ancho_ventana": (1, 12, "int"),
}


def _spread_frame(df_a, df_b, ventana):
    # df_a = gbpusd (pata larga cuando el spread está barato)
    # df_b = eurusd (pata corta cuando el spread está barato)
    idx = df_a.index.intersection(df_b.index).sort_values()
    close_a = df_a["close"].reindex(idx)
    close_b = df_b["close"].reindex(idx)

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()
    z = (spread - media) / desv

    hora = pd.Series(idx.hour, index=idx)

    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "desv": desv,
            "z": z,
            "hora": hora,
        },
        index=idx,
    )
    return out


def indicators(df_a, df_b, ventana, umbral_z, hold_max, hora_ini, ancho_ventana):
    ind = _spread_frame(df_a, df_b, ventana)
    horas_desde_inicio = (ind["hora"] - hora_ini) % 24
    ind["en_ventana"] = horas_desde_inicio < ancho_ventana
    ind["umbral_largo"] = -umbral_z
    ind["umbral_corto"] = umbral_z
    return ind


def generate_signals(df_a, df_b, ventana, umbral_z, hold_max, hora_ini, ancho_ventana):
    ind = indicators(df_a, df_b, ventana, umbral_z, hold_max, hora_ini, ancho_ventana)
    idx = ind.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = ind["z"].to_numpy()
    en_ventana = ind["en_ventana"].to_numpy()

    position = 0  # 0: plano, 1: largo el spread, -1: corto el spread
    entry_bar = -1

    for i in range(n):
        zi = z_vals[i]
        if np.isnan(zi):
            continue

        if position == 0:
            if en_ventana[i] and zi < -umbral_z:
                entradas_largo.iloc[i] = True
                position = 1
                entry_bar = i
            elif en_ventana[i] and zi > umbral_z:
                entradas_corto.iloc[i] = True
                position = -1
                entry_bar = i
        elif position == 1:
            bars_held = i - entry_bar
            if zi >= 0.0 or bars_held >= hold_max:
                salidas_largo.iloc[i] = True
                position = 0
                entry_bar = -1
        elif position == -1:
            bars_held = i - entry_bar
            if zi <= 0.0 or bars_held >= hold_max:
                salidas_corto.iloc[i] = True
                position = 0
                entry_bar = -1

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto