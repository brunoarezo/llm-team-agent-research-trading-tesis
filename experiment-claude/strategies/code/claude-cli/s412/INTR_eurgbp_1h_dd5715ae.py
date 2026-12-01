import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_ini": (0, 23, "int"),
    "ancho_ventana": (1, 6, "int"),
    "pct_rango": (0.1, 0.5, "float"),
    "rango_win": (10, 150, "int"),
    "hold_bars": (2, 15, "int"),
}


def indicators(df, hora_ini, ancho_ventana, pct_rango, rango_win, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    high_n = high.rolling(rango_win).max().shift(1)
    low_n = low.rolling(rango_win).min().shift(1)
    rango = high_n - low_n

    nivel_umbral = low_n + pct_rango * rango
    nivel_medio = low_n + 0.5 * rango

    close_prev = close.shift(1)

    hora = df.index.hour
    ini = hora_ini % 24
    fin = (hora_ini + ancho_ventana) % 24
    if ini < fin:
        en_ventana = (hora >= ini) & (hora < fin)
    else:
        en_ventana = (hora >= ini) | (hora < fin)
    en_ventana = pd.Series(en_ventana, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["high_n"] = high_n
    out["low_n"] = low_n
    out["rango"] = rango
    out["nivel_umbral"] = nivel_umbral
    out["nivel_medio"] = nivel_medio
    out["close_prev"] = close_prev
    out["en_ventana"] = en_ventana.astype(float)
    out["condicion_bajo_rango"] = (close_prev < nivel_umbral).astype(float)

    return out


def generate_signals(df, hora_ini, ancho_ventana, pct_rango, rango_win, hold_bars):
    close = df["close"]
    ind = indicators(df, hora_ini, ancho_ventana, pct_rango, rango_win, hold_bars)

    cond_valida = ind["high_n"].notna() & ind["low_n"].notna()
    entrada_cruda = (
        (ind["en_ventana"] > 0.5)
        & (ind["condicion_bajo_rango"] > 0.5)
        & cond_valida
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_pos = 0
    nivel_medio_actual = np.nan

    entrada_arr = entrada_cruda.values
    close_arr = close.values
    nivel_medio_arr = ind["nivel_medio"].values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_posicion:
            barras_en_pos += 1
            salida_tiempo = barras_en_pos >= hold_bars
            salida_nivel = (
                not math.isnan(nivel_medio_actual) and close_arr[i] > nivel_medio_actual
            )
            if salida_tiempo or salida_nivel:
                exits_arr[i] = True
                en_posicion = False
                barras_en_pos = 0
                nivel_medio_actual = np.nan
            continue

        if entrada_arr[i]:
            entries_arr[i] = True
            en_posicion = True
            barras_en_pos = 0
            nivel_medio_actual = nivel_medio_arr[i]

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits