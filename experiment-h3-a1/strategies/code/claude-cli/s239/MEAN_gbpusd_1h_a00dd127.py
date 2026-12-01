import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_seq": (2, 6, "int"),
    "n_banda": (10, 60, "int"),
    "k_banda": (1.0, 3.0, "float"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, n_seq, n_banda, k_banda, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    media = close.rolling(n_banda).mean()
    desv = close.rolling(n_banda).std()
    banda_inferior = media - k_banda * desv

    bajista = close < close.shift(1)
    racha_bajista = bajista.rolling(n_seq).sum() == n_seq

    rango = high - low
    rango_prev = rango.shift(1)
    agotamiento = rango <= rango_prev

    debajo_banda = close < banda_inferior

    out = pd.DataFrame(index=df.index)
    out["media"] = media
    out["desv"] = desv
    out["banda_inferior"] = banda_inferior
    out["rango"] = rango
    out["rango_prev"] = rango_prev
    out["racha_bajista"] = racha_bajista.astype(float)
    out["agotamiento"] = agotamiento.astype(float)
    out["debajo_banda"] = debajo_banda.astype(float)
    return out


def generate_signals(df, n_seq, n_banda, k_banda, hold_max):
    ind = indicators(df, n_seq, n_banda, k_banda, hold_max)
    close = df["close"]

    condicion_entrada = (
        (ind["racha_bajista"] == 1.0)
        & (ind["debajo_banda"] == 1.0)
        & (ind["agotamiento"] == 1.0)
    )

    valid = ind["media"].notna() & ind["banda_inferior"].notna() & ind["rango_prev"].notna()
    condicion_entrada = condicion_entrada & valid

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    en_posicion = False
    barras_en_posicion = 0
    media_vals = ind["media"].to_numpy()
    close_vals = close.to_numpy()
    entrada_vals = condicion_entrada.to_numpy()

    for i in range(n):
        if not en_posicion:
            if entrada_vals[i]:
                entries[i] = True
                en_posicion = True
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            salida_por_media = (
                not np.isnan(media_vals[i]) and close_vals[i] > media_vals[i]
            )
            salida_por_tiempo = barras_en_posicion >= hold_max
            if salida_por_media or salida_por_tiempo:
                exits[i] = True
                en_posicion = False
                barras_en_posicion = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits