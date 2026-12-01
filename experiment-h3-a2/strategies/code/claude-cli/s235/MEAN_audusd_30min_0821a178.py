import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_ini": (0, 6, "int"),
    "ancho": (4, 10, "int"),
    "n": (10, 60, "int"),
    "pct": (0.05, 0.35, "float"),
    "hold_max": (4, 40, "int"),
}


def indicators(df, hora_ini, ancho, n, pct, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rango_max = high.rolling(n).max().shift(1)
    rango_min = low.rolling(n).min().shift(1)
    rango = rango_max - rango_min
    rango_mediana = rango.rolling(200).median()

    umbral_entrada = rango_min + pct * rango
    punto_medio = rango_min + 0.5 * rango

    hora = df.index.hour
    hora_fin = (hora_ini + ancho) % 24
    if hora_ini < hora_fin:
        en_ventana = (hora >= hora_ini) & (hora < hora_fin)
    else:
        en_ventana = (hora >= hora_ini) | (hora < hora_fin)
    en_ventana = pd.Series(en_ventana, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["rango_max"] = rango_max
    out["rango_min"] = rango_min
    out["rango"] = rango
    out["rango_mediana"] = rango_mediana
    out["umbral_entrada"] = umbral_entrada
    out["punto_medio"] = punto_medio
    out["en_ventana"] = en_ventana
    out["close"] = close
    return out


def generate_signals(df, hora_ini, ancho, n, pct, hold_max):
    ind = indicators(df, hora_ini, ancho, n, pct, hold_max)
    close = df["close"]

    cond_entrada = (
        ind["en_ventana"]
        & (close < ind["umbral_entrada"])
        & (ind["rango"] > ind["rango_mediana"])
        & ind["rango_max"].notna()
        & ind["rango_min"].notna()
        & ind["rango_mediana"].notna()
    )

    n_bars = len(df)
    entries = np.zeros(n_bars, dtype=bool)
    exits = np.zeros(n_bars, dtype=bool)

    close_vals = close.values
    cond_vals = cond_entrada.values
    punto_medio_vals = ind["punto_medio"].values

    en_posicion = False
    barras_en_pos = 0
    objetivo_salida = np.nan

    for i in range(n_bars):
        if en_posicion:
            barras_en_pos += 1
            if close_vals[i] > objetivo_salida or barras_en_pos >= hold_max:
                exits[i] = True
                en_posicion = False
                barras_en_pos = 0
                objetivo_salida = np.nan
            continue

        if cond_vals[i]:
            entries[i] = True
            en_posicion = True
            barras_en_pos = 0
            objetivo_salida = punto_medio_vals[i]

    entradas = pd.Series(entries, index=df.index)
    salidas = pd.Series(exits, index=df.index)
    return entradas, salidas