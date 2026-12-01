import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_bajistas": (2, 8, "int"),
    "atr_n": (5, 30, "int"),
    "atr_mult": (0.5, 1.5, "float"),
    "ventana_ma": (10, 60, "int"),
    "k_banda": (0.5, 3.0, "float"),
}


def indicators(df, n_bajistas, atr_n, atr_mult, ventana_ma, k_banda):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()
    atr_media_100 = atr.rolling(window=100, min_periods=100).mean()

    ma = close.rolling(window=ventana_ma, min_periods=ventana_ma).mean()
    std = close.rolling(window=ventana_ma, min_periods=ventana_ma).std()
    banda_inferior = ma - k_banda * std

    bajista = (close < open_).astype(int)
    racha_bajista = bajista.rolling(window=n_bajistas, min_periods=n_bajistas).sum()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_media_100"] = atr_media_100
    out["ma"] = ma
    out["std"] = std
    out["banda_inferior"] = banda_inferior
    out["racha_bajista"] = racha_bajista
    out["contraccion_rango"] = atr < atr_mult * atr_media_100
    out["lejos_de_media"] = close < banda_inferior
    out["secuencia_completa"] = racha_bajista >= n_bajistas

    return out


def generate_signals(df, n_bajistas, atr_n, atr_mult, ventana_ma, k_banda):
    ind = indicators(df, n_bajistas, atr_n, atr_mult, ventana_ma, k_banda)
    close = df["close"]

    condicion_a = ind["secuencia_completa"]
    condicion_b = ind["contraccion_rango"]
    condicion_c = ind["lejos_de_media"]

    entries = (condicion_a & condicion_b & condicion_c).fillna(False)

    salida_reversion = (close > ind["ma"]).fillna(False)

    hold_max = 30
    en_posicion = False
    barras_en_posicion = 0
    exits = pd.Series(False, index=df.index)

    entries_arr = entries.to_numpy()
    salida_arr = salida_reversion.to_numpy()
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if en_posicion:
            barras_en_posicion += 1
            if salida_arr[i] or barras_en_posicion >= hold_max:
                exits_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0
        if not en_posicion and entries_arr[i] and not exits_arr[i]:
            en_posicion = True
            barras_en_posicion = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits