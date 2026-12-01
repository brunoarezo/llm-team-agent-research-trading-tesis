import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_rapida": (5, 25, "int"),
    "n_lenta": (20, 80, "int"),
    "n_canal": (5, 40, "int"),
    "hold_max": (10, 120, "int"),
}


def indicators(df, n_rapida, n_lenta, n_canal, hold_max):
    close = df["close"]

    ma_rapida = close.rolling(n_rapida).mean()
    ma_lenta = close.rolling(n_lenta).mean()

    estructura_alcista = ma_rapida > ma_lenta
    retroceso_somero = (close < ma_rapida) & (close > ma_lenta)
    reanudacion = close > close.shift(1)

    canal_inferior = df["low"].rolling(n_canal).min().shift(1)

    out = pd.DataFrame(index=df.index)
    out["ma_rapida"] = ma_rapida
    out["ma_lenta"] = ma_lenta
    out["estructura_alcista"] = estructura_alcista
    out["retroceso_somero"] = retroceso_somero
    out["reanudacion"] = reanudacion
    out["canal_inferior"] = canal_inferior

    return out


def generate_signals(df, n_rapida, n_lenta, n_canal, hold_max):
    ind = indicators(df, n_rapida, n_lenta, n_canal, hold_max)
    close = df["close"]

    entries_raw = (
        ind["estructura_alcista"]
        & ind["retroceso_somero"]
        & ind["reanudacion"]
    ).fillna(False)

    cruce_bajista = (ind["ma_rapida"] < ind["ma_lenta"]).fillna(False)
    salida_canal = (close < ind["canal_inferior"]).fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    en_posicion = False
    barras_en_posicion = 0

    entries_raw_arr = entries_raw.to_numpy()
    cruce_bajista_arr = cruce_bajista.to_numpy()
    salida_canal_arr = salida_canal.to_numpy()

    for i in range(n):
        if not en_posicion:
            if entries_raw_arr[i]:
                entries[i] = True
                en_posicion = True
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            salir = cruce_bajista_arr[i] or salida_canal_arr[i] or (barras_en_posicion >= hold_max)
            if salir:
                exits[i] = True
                en_posicion = False
                barras_en_posicion = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits