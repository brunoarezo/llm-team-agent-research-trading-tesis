import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_lenta": (30, 100, "int"),
    "n_rapida": (5, 25, "int"),
    "pendiente_n": (3, 15, "int"),
    "k": (1.0, 4.0, "float"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, n_lenta, n_rapida, pendiente_n, k, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    media_lenta = close.rolling(n_lenta).mean()
    media_rapida = close.rolling(n_rapida).mean()

    pendiente = (media_lenta - media_lenta.shift(pendiente_n)) / pendiente_n

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr_rapido = tr.rolling(n_rapida).mean()

    banda_inferior = media_rapida - k * atr_rapido

    out = pd.DataFrame(index=df.index)
    out["media_lenta"] = media_lenta
    out["media_rapida"] = media_rapida
    out["pendiente"] = pendiente
    out["atr_rapido"] = atr_rapido
    out["banda_inferior"] = banda_inferior
    out["hold_max"] = hold_max
    return out


def generate_signals(df, n_lenta, n_rapida, pendiente_n, k, hold_max):
    ind = indicators(df, n_lenta, n_rapida, pendiente_n, k, hold_max)
    close = df["close"]

    tendencia_alcista = ind["pendiente"] > 0
    debajo_banda_actual = close < ind["banda_inferior"]
    debajo_banda_previa = close.shift(1) < ind["banda_inferior"].shift(1)

    entries = tendencia_alcista & debajo_banda_actual & debajo_banda_previa
    entries = entries.fillna(False)

    cruce_superior = close > ind["media_rapida"]
    cruce_superior = cruce_superior.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_pos = 0

    entries_arr = entries.to_numpy()
    cruce_arr = cruce_superior.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_posicion:
            barras_en_pos += 1
            if cruce_arr[i] or barras_en_pos >= hold_max:
                exits_arr[i] = True
                en_posicion = False
                barras_en_pos = 0
        elif entries_arr[i]:
            en_posicion = True
            barras_en_pos = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits