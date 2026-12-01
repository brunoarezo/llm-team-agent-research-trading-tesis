import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_barras": (6, 48, "int"),
    "umbral_caida": (0.02, 0.12, "float"),
    "mult_rango": (0.8, 2.5, "float"),
    "hold_max": (6, 72, "int"),
    "stop_pct": (0.02, 0.10, "float"),
}


def indicators(df, n_barras, umbral_caida, mult_rango, hold_max, stop_pct):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ret_n = close / close.shift(n_barras) - 1

    rango = (high - low) / close
    rango_medio = rango.rolling(100, min_periods=100).mean()

    es_finde = df.index.dayofweek.isin([5, 6])
    es_finde = pd.Series(es_finde, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["ret_n"] = ret_n
    out["rango"] = rango
    out["rango_medio"] = rango_medio
    out["rango_ratio"] = rango / rango_medio
    out["es_finde"] = es_finde.astype(float)

    return out


def generate_signals(df, n_barras, umbral_caida, mult_rango, hold_max, stop_pct):
    close = df["close"]
    ind = indicators(df, n_barras, umbral_caida, mult_rango, hold_max, stop_pct)

    ret_n = ind["ret_n"]
    rango_ratio = ind["rango_ratio"]
    es_finde = ind["es_finde"] > 0.5

    cond_caida = ret_n < -umbral_caida
    cond_rango = rango_ratio > mult_rango

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    precio_entrada = np.nan
    caida_medida = np.nan
    barras_en_pos = 0

    valid = ind["rango_medio"].notna() & ret_n.notna()

    close_vals = close.values
    es_finde_vals = es_finde.values
    cond_caida_vals = cond_caida.values
    cond_rango_vals = cond_rango.values
    valid_vals = valid.values
    ret_n_vals = ret_n.values

    n = len(df)
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_posicion:
            barras_en_pos += 1
            precio_actual = close_vals[i]
            nivel_recuperacion = precio_entrada + (abs(caida_medida) * precio_entrada) / 2.0
            nivel_stop = precio_entrada * (1 - stop_pct)

            salir = False
            if barras_en_pos >= hold_max:
                salir = True
            if precio_actual > nivel_recuperacion:
                salir = True
            if precio_actual < nivel_stop:
                salir = True

            if salir:
                exits_arr[i] = True
                en_posicion = False
                precio_entrada = np.nan
                caida_medida = np.nan
                barras_en_pos = 0
        else:
            if (
                valid_vals[i]
                and es_finde_vals[i]
                and cond_caida_vals[i]
                and cond_rango_vals[i]
            ):
                entries_arr[i] = True
                en_posicion = True
                precio_entrada = close_vals[i]
                caida_medida = ret_n_vals[i]
                barras_en_pos = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits