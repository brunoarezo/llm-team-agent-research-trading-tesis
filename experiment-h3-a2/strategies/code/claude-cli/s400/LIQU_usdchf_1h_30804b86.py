import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (18, 23, "int"),
    "ratio_rango": (0.5, 1.5, "float"),
    "ventana_rango": (8, 60, "int"),
    "hold_bars": (2, 6, "int"),
}


def indicators(df, hora_entrada, ratio_rango, ventana_rango, hold_bars):
    rango = df["high"] - df["low"]
    rango_prev = rango.shift(1)
    media_rango_prev = rango_prev.rolling(window=ventana_rango, min_periods=ventana_rango).mean()

    hora_utc = df.index.hour

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["rango_prev"] = rango_prev
    out["media_rango_prev"] = media_rango_prev
    out["ratio_rango_prev"] = rango_prev / media_rango_prev
    out["hora_utc"] = hora_utc
    out["libro_fino"] = out["ratio_rango_prev"] < ratio_rango
    return out


def generate_signals(df, hora_entrada, ratio_rango, ventana_rango, hold_bars):
    ind = indicators(df, hora_entrada, ratio_rango, ventana_rango, hold_bars)

    es_hora = ind["hora_utc"] == hora_entrada
    libro_fino = ind["libro_fino"].fillna(False)

    entries = (es_hora & libro_fino).fillna(False)

    n = len(df)
    idx_entries = np.flatnonzero(entries.to_numpy())
    exits_arr = np.zeros(n, dtype=bool)
    for i in idx_entries:
        j = i + hold_bars
        if j < n:
            exits_arr[j] = True

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits