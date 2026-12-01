import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre": (12, 19, "int"),
    "pos_min": (0.5, 0.9, "float"),
    "umbral_ret": (0.005, 0.05, "float"),
    "hold_bars": (1, 10, "int"),
    "max_bars": (10, 40, "int"),
}


def indicators(df, hora_cierre, pos_min, umbral_ret, hold_bars, max_bars):
    dia = df.index.date

    open_dia = df.groupby(dia)["open"].transform("first")
    high_dia = df.groupby(dia)["high"].cummax()
    low_dia = df.groupby(dia)["low"].cummin()

    rango_dia = (high_dia - low_dia).replace(0.0, np.nan)
    pos_rango = (df["close"] - low_dia) / rango_dia
    retorno_sesion = df["close"] / open_dia - 1.0
    es_hora_cierre = (df.index.hour == hora_cierre).astype(float)

    out = pd.DataFrame(
        {
            "open_dia": open_dia,
            "high_dia": high_dia,
            "low_dia": low_dia,
            "rango_dia": rango_dia,
            "pos_rango": pos_rango,
            "retorno_sesion": retorno_sesion,
            "es_hora_cierre": es_hora_cierre,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_cierre, pos_min, umbral_ret, hold_bars, max_bars):
    ind = indicators(df, hora_cierre, pos_min, umbral_ret, hold_bars, max_bars)

    cond_hora = ind["es_hora_cierre"] > 0.5
    cond_pos = ind["pos_rango"] > pos_min
    cond_ret = ind["retorno_sesion"] > -umbral_ret

    entries = (cond_hora & cond_pos & cond_ret).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    entry_positions = np.flatnonzero(entries.to_numpy())

    for i in entry_positions:
        j_hold = i + hold_bars
        j_max = i + max_bars
        if j_hold < n:
            exits.iloc[j_hold] = True
        if j_max < n and j_max != j_hold:
            exits.iloc[j_max] = True

    return entries, exits