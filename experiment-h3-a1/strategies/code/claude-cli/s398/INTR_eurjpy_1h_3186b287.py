import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "dia_semana": (0, 4, "int"),
    "hora_tramo": (0, 20, "int"),
    "ancho_tramo": (2, 8, "int"),
    "lookback_debil": (2, 10, "int"),
    "hold_bars": (2, 15, "int"),
}


def indicators(df, dia_semana, hora_tramo, ancho_tramo, lookback_debil, hold_bars):
    idx = df.index
    dow = idx.dayofweek
    hour = idx.hour

    dia_fin = (dia_semana + 1) % 5

    dia_match = (dow == dia_semana) | (dow == dia_fin)
    hora_ini = hora_tramo % 24
    hora_fin = (hora_tramo + ancho_tramo) % 24

    if hora_ini < hora_fin:
        hora_match = (hour >= hora_ini) & (hour < hora_fin)
    else:
        hora_match = (hour >= hora_ini) | (hour < hora_fin)

    ret_acum = df["close"].pct_change(periods=lookback_debil)

    out = pd.DataFrame(index=idx)
    out["dia_match"] = dia_match.astype(int)
    out["hora_match"] = hora_match.astype(int)
    out["ret_acum"] = ret_acum
    out["tramo_valido"] = (dia_match & hora_match).astype(int)

    return out


def generate_signals(df, dia_semana, hora_tramo, ancho_tramo, lookback_debil, hold_bars):
    ind = indicators(df, dia_semana, hora_tramo, ancho_tramo, lookback_debil, hold_bars)

    tramo_valido = ind["tramo_valido"].astype(bool)
    ret_debil = ind["ret_acum"] < 0

    senal_cruda = tramo_valido & ret_debil & ret_debil.notna()

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_restantes = 0

    senal_arr = senal_cruda.values
    n = len(df)
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_posicion:
            barras_restantes -= 1
            if barras_restantes <= 0:
                exits_arr[i] = True
                en_posicion = False
        else:
            if senal_arr[i]:
                entries_arr[i] = True
                en_posicion = True
                barras_restantes = hold_bars

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits