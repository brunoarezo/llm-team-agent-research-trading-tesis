import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.2, 1.0, "float"),
    "hold_max": (5, 60, "int"),
    "ventana_horas": (2, 8, "int"),
}


def _overlap_mask(index, ventana_horas, h_ini=14):
    horas = index.hour + index.minute / 60.0
    return (horas >= h_ini) & (horas < h_ini + ventana_horas)


def indicators(df_a, df_b, lookback, entry_z, exit_z, hold_max, ventana_horas):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    ratio = close_a / close_b
    media = ratio.rolling(window=lookback, min_periods=lookback).mean()
    desviacion = ratio.rolling(window=lookback, min_periods=lookback).std()
    z = (ratio - media) / desviacion.replace(0.0, np.nan)

    en_ventana = pd.Series(_overlap_mask(idx, ventana_horas), index=idx)

    out = pd.DataFrame(
        {
            "ratio": ratio,
            "media": media,
            "desviacion": desviacion,
            "z": z,
            "en_ventana": en_ventana,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, lookback, entry_z, exit_z, hold_max, ventana_horas):
    ind = indicators(df_a, df_b, lookback, entry_z, exit_z, hold_max, ventana_horas)
    idx = ind.index

    z = ind["z"]
    en_ventana = ind["en_ventana"].fillna(False)

    z_valido = z.notna()

    entradas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    z_vals = z.values
    ventana_vals = en_ventana.values
    valido_vals = z_valido.values

    for i in range(len(idx)):
        zi = z_vals[i]
        ventana_ok = ventana_vals[i]
        valido = valido_vals[i]

        if en_largo:
            barras_en_pos += 1
            if not valido:
                salidas_largo.iloc[i] = True
                en_largo = False
                barras_en_pos = 0
            elif abs(zi) < exit_z or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            if not valido:
                salidas_corto.iloc[i] = True
                en_corto = False
                barras_en_pos = 0
            elif abs(zi) < exit_z or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                en_corto = False
                barras_en_pos = 0

        if not en_largo and not en_corto and valido and ventana_ok:
            if zi < -entry_z:
                entradas_largo.iloc[i] = True
                en_largo = True
                barras_en_pos = 0
            elif zi > entry_z:
                entradas_corto.iloc[i] = True
                en_corto = True
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto