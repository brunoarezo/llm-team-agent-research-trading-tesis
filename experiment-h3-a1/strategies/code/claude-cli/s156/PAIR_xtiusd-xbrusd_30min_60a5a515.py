import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (10, 100, "int"),
    "z_entry": (1.0, 3.5, "float"),
    "z_exit": (0.0, 1.5, "float"),
    "tick_mult": (1.0, 3.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, lookback, z_entry, z_exit, tick_mult, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b

    media = spread.rolling(window=lookback, min_periods=lookback).mean()
    desvio = spread.rolling(window=lookback, min_periods=lookback).std()
    z = (spread - media) / desvio.replace(0, np.nan)

    vol_a = df_a["volume"]
    vol_b = df_b["volume"]
    vol_a_media = vol_a.rolling(window=lookback, min_periods=lookback).mean()
    vol_b_media = vol_b.rolling(window=lookback, min_periods=lookback).mean()

    ratio_tics_a = vol_a / vol_a_media.replace(0, np.nan)
    ratio_tics_b = vol_b / vol_b_media.replace(0, np.nan)
    actividad = (ratio_tics_a > tick_mult) | (ratio_tics_b > tick_mult)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desvio"] = desvio
    out["z"] = z
    out["ratio_tics_a"] = ratio_tics_a
    out["ratio_tics_b"] = ratio_tics_b
    out["actividad"] = actividad.astype(bool)
    out["limite_entrada_largo"] = -z_entry
    out["limite_entrada_corto"] = z_entry
    out["limite_salida_largo"] = -z_exit
    out["limite_salida_corto"] = z_exit
    out["hold_max"] = hold_max
    return out


def generate_signals(df_a, df_b, lookback, z_entry, z_exit, tick_mult, hold_max):
    ind = indicators(df_a, df_b, lookback, z_entry, z_exit, tick_mult, hold_max)
    z = ind["z"]
    actividad = ind["actividad"]
    n = len(z)

    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    z_vals = z.values
    act_vals = actividad.values

    posicion = 0  # 0 = plano, 1 = largo del spread, -1 = corto del spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        ai = act_vals[i]

        if np.isnan(zi):
            continue

        if posicion == 0:
            if zi <= -z_entry and ai:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zi >= z_entry and ai:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0

        elif posicion == 1:
            barras_en_pos += 1
            if zi >= -z_exit or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

        elif posicion == -1:
            barras_en_pos += 1
            if zi <= z_exit or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto