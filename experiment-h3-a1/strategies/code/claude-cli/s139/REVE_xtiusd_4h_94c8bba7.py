import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_long": (100, 300, "int"),
    "ma_short": (5, 30, "int"),
    "atr_n": (7, 30, "int"),
    "drop_atr": (0.6, 2.2, "float"),
    "hold_max": (3, 40, "int"),
}


def indicators(df, ma_long, ma_short, atr_n, drop_atr, hold_max):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]

    media_larga = close.rolling(ma_long).mean()
    media_corta = close.rolling(ma_short).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    retorno_barra = close - open_
    shock_atr = retorno_barra / atr

    regimen_alcista = close > media_larga

    out = pd.DataFrame(
        {
            "media_larga": media_larga,
            "media_corta": media_corta,
            "atr": atr,
            "retorno_barra": retorno_barra,
            "shock_atr": shock_atr,
            "regimen_alcista": regimen_alcista,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ma_long, ma_short, atr_n, drop_atr, hold_max):
    ind = indicators(df, ma_long, ma_short, atr_n, drop_atr, hold_max)
    close = df["close"]

    regimen_alcista = ind["regimen_alcista"]
    shock_purga = (ind["retorno_barra"] < 0) & (ind["shock_atr"] <= -drop_atr)

    señal_entrada_barra = regimen_alcista & shock_purga
    entries = señal_entrada_barra.shift(1).fillna(False).astype(bool)

    salida_media = close > ind["media_corta"]

    n = len(df)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    entries_arr = entries.to_numpy()
    salida_media_arr = salida_media.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            if salida_media_arr[i] or barras_en_posicion >= hold_max:
                exits_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0
                continue

        if not en_posicion and entries_arr[i]:
            en_posicion = True
            barras_en_posicion = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits