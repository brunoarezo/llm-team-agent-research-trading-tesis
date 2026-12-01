import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_comp": (3, 15, "int"),
    "comp_max": (0.5, 0.95, "float"),
    "n_canal": (5, 40, "int"),
    "act_min": (1.0, 2.5, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, n_comp, comp_max, n_canal, act_min, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    # Rango verdadero simplificado (barra actual)
    tr = high - low

    # Compresion de rango: media corta de TR sobre media larga de TR.
    # Se usa shift(1) para que, al evaluar la barra de ruptura, la
    # compresion refleje solo barras YA CERRADAS antes de dicha barra.
    tr_short_mean = tr.rolling(n_comp).mean()
    tr_long_mean = tr.rolling(50).mean()
    rango_comp = tr_short_mean / tr_long_mean
    rango_comp_prev = rango_comp.shift(1)

    # Techo/suelo del canal: maximo/minimo de las n_canal barras
    # ANTERIORES a la actual (shift(1) evita usar la propia barra).
    techo = high.rolling(n_canal).max().shift(1)
    suelo = low.rolling(n_canal).min().shift(1)

    # Actividad de tics: volumen de la barra actual vs. la media de
    # volumen de las 50 barras previas (la media se calcula con
    # shift(1) para no incluir la barra actual en su propio promedio).
    vol_mean_prev = volume.rolling(50).mean().shift(1)
    act_exp = volume / vol_mean_prev

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["rango_comp"] = rango_comp
    out["rango_comp_prev"] = rango_comp_prev
    out["techo"] = techo
    out["suelo"] = suelo
    out["act_exp"] = act_exp
    return out


def generate_signals(df, n_comp, comp_max, n_canal, act_min, hold_max):
    ind = indicators(df, n_comp, comp_max, n_canal, act_min, hold_max)
    close = df["close"]

    # Compresion previa + ruptura confirmada al cierre + actividad
    # de tics expandida simultaneamente (no se contradicen: la
    # compresion se mide ANTES de la barra de ruptura, la ruptura y
    # la actividad se miden EN la barra de ruptura).
    cond_comp = ind["rango_comp_prev"] < comp_max
    cond_break = close > ind["techo"]
    cond_act = ind["act_exp"] > act_min

    entries = (cond_comp & cond_break & cond_act).fillna(False)

    exit_struct = (close < ind["suelo"]).fillna(False)

    entries_arr = entries.to_numpy()
    exit_struct_arr = exit_struct.to_numpy()
    n = len(df)
    exits_arr = np.zeros(n, dtype=bool)

    in_pos = False
    bars_in_pos = 0
    for i in range(n):
        if in_pos:
            bars_in_pos += 1
            if exit_struct_arr[i] or bars_in_pos >= hold_max:
                exits_arr[i] = True
                in_pos = False
                bars_in_pos = 0
        if (not in_pos) and entries_arr[i]:
            in_pos = True
            bars_in_pos = 0

    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits