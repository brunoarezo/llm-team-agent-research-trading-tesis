import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (10, 60, "int"),
    "atr_n": (7, 30, "int"),
    "compresion": (0.5, 1.2, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, donchian_n, atr_n, compresion, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    # Máximo y mínimo de Donchian (sin incluir la barra actual para evitar look-ahead)
    donchian_high = high.shift(1).rolling(donchian_n).max()
    donchian_low_exit = low.shift(1).rolling(max(int(donchian_n / 2), 1)).min()

    # ATR clásico
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    # Mediana móvil del ATR sobre las últimas 100 barras (excluyendo la actual)
    atr_median_100 = atr.shift(1).rolling(100).median()
    umbral_compresion = atr_median_100 * compresion

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_low_exit"] = donchian_low_exit
    out["atr"] = atr
    out["atr_median_100"] = atr_median_100
    out["umbral_compresion"] = umbral_compresion
    out["comprimido"] = atr < umbral_compresion
    return out


def generate_signals(df, donchian_n, atr_n, compresion, hold_max):
    ind = indicators(df, donchian_n, atr_n, compresion, hold_max)
    close = df["close"]

    ruptura = close > ind["donchian_high"]
    comprimido = ind["comprimido"].fillna(False)

    entries = (ruptura & comprimido).fillna(False)

    # Salida por ruptura del mínimo de Donchian/2, calculada barra a barra
    salida_rango = (close < ind["donchian_low_exit"]).fillna(False)

    # Salida por tiempo máximo en la posición, respetando la secuencia entrada/salida
    exits = pd.Series(False, index=df.index)
    en_posicion = False
    barras_en_posicion = 0

    entries_arr = entries.to_numpy()
    salida_rango_arr = salida_rango.to_numpy()
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if en_posicion:
            barras_en_posicion += 1
            if salida_rango_arr[i] or barras_en_posicion >= hold_max:
                exits_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0
        elif entries_arr[i]:
            en_posicion = True
            barras_en_posicion = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits