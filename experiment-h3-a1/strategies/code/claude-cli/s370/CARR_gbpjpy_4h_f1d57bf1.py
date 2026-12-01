import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_lento": (50, 150, "int"),
    "n_canal": (10, 40, "int"),
    "n_atr": (7, 21, "int"),
    "hold_max": (10, 60, "int"),
}


def indicators(df, n_lento, n_canal, n_atr, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_lenta = close.rolling(n_lento).mean()

    donchian_high = high.rolling(n_canal).max()
    donchian_low = low.rolling(n_canal).min()
    rango_canal = (donchian_high - donchian_low).replace(0, np.nan)
    posicion_canal = (close - donchian_low) / rango_canal

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(n_atr).mean()
    atr_mediana = atr.rolling(4 * n_atr).median()

    out = pd.DataFrame(index=df.index)
    out["sma_lenta"] = sma_lenta
    out["donchian_high"] = donchian_high
    out["donchian_low"] = donchian_low
    out["posicion_canal"] = posicion_canal
    out["atr"] = atr
    out["atr_mediana"] = atr_mediana
    return out


def generate_signals(df, n_lento, n_canal, n_atr, hold_max):
    ind = indicators(df, n_lento, n_canal, n_atr, hold_max)
    close = df["close"]

    estructura_intacta = close > ind["sma_lenta"]
    retroceso_contenido = ind["posicion_canal"] <= (1.0 / 3.0)
    vol_comprimida = ind["atr"] < ind["atr_mediana"]

    entries = (estructura_intacta & retroceso_contenido & vol_comprimida).fillna(False)

    tercio_superior = ind["posicion_canal"] >= (2.0 / 3.0)
    desarme = close < ind["sma_lenta"]
    exits_senal = (tercio_superior | desarme).fillna(False)

    n = len(df)
    entries_arr = entries.to_numpy()
    exits_arr = exits_senal.to_numpy()
    salidas_final = np.zeros(n, dtype=bool)

    en_posicion = False
    barras_en_posicion = 0
    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            if exits_arr[i] or barras_en_posicion >= hold_max:
                salidas_final[i] = True
                en_posicion = False
                barras_en_posicion = 0
        else:
            if entries_arr[i]:
                en_posicion = True
                barras_en_posicion = 0

    exits = pd.Series(salidas_final, index=df.index)

    return entries, exits