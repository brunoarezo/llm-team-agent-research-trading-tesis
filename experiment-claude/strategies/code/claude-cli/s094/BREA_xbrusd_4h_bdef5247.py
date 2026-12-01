import pandas as pd
import numpy as np

PARAM_SPACE = {
    "canal_n": (40, 150, "int"),
    "filtro_n": (60, 250, "int"),
    "salida_n": (10, 60, "int"),
    "stop_atr": (2.0, 6.0, "float"),
}


def indicators(df, canal_n, filtro_n, salida_n, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    canal_alto = high.rolling(canal_n).max().shift(1)
    canal_bajo_salida = low.rolling(salida_n).min().shift(1)
    media_filtro = close.rolling(filtro_n).mean()

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(20).mean()

    out = pd.DataFrame(index=df.index)
    out["canal_alto"] = canal_alto
    out["canal_bajo_salida"] = canal_bajo_salida
    out["media_filtro"] = media_filtro
    out["atr20"] = atr
    return out


def generate_signals(df, canal_n, filtro_n, salida_n, stop_atr):
    close = df["close"]
    ind = indicators(df, canal_n, filtro_n, salida_n, stop_atr)

    canal_alto = ind["canal_alto"]
    canal_bajo_salida = ind["canal_bajo_salida"]
    media_filtro = ind["media_filtro"]
    atr = ind["atr20"]

    entradas_raw = (close > canal_alto) & (close > media_filtro)
    entradas_raw = entradas_raw.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    max_desde_entrada = np.nan

    close_vals = close.values
    canal_bajo_vals = canal_bajo_salida.values
    atr_vals = atr.values
    entradas_vals = entradas_raw.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        c = close_vals[i]

        if en_posicion:
            if c > max_desde_entrada:
                max_desde_entrada = c

            salida_canal = (not np.isnan(canal_bajo_vals[i])) and (c < canal_bajo_vals[i])

            atr_i = atr_vals[i]
            salida_stop = (
                not np.isnan(atr_i)
                and not np.isnan(max_desde_entrada)
                and (max_desde_entrada - c) >= stop_atr * atr_i
            )

            if salida_canal or salida_stop:
                exits_arr[i] = True
                en_posicion = False
                max_desde_entrada = np.nan
        else:
            if entradas_vals[i]:
                entries_arr[i] = True
                en_posicion = True
                max_desde_entrada = c

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits