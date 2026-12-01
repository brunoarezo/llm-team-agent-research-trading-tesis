import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_larga": (50, 250, "int"),
    "l_lookback": (5, 30, "int"),
    "a_atr": (5, 30, "int"),
    "d_umbral": (0.5, 3.0, "float"),
    "h_barras": (3, 30, "int"),
}


def indicators(df, ma_larga, l_lookback, a_atr, d_umbral, h_barras):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]

    ma_larga_serie = close.rolling(ma_larga).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(a_atr).mean()

    barra_bajista = close < open_
    dos_bajistas = barra_bajista & barra_bajista.shift(1)

    max_l = high.rolling(l_lookback).max()
    max_l_prev = max_l.shift(1)
    caida = max_l_prev - close

    caida_en_atr = caida / atr

    out = pd.DataFrame(index=df.index)
    out["ma_larga"] = ma_larga_serie
    out["atr"] = atr
    out["max_l_prev"] = max_l_prev
    out["caida"] = caida
    out["caida_en_atr"] = caida_en_atr
    out["dos_bajistas"] = dos_bajistas.astype(float)
    out["regimen_alcista"] = (close > ma_larga_serie).astype(float)

    return out


def generate_signals(df, ma_larga, l_lookback, a_atr, d_umbral, h_barras):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]

    ind = indicators(df, ma_larga, l_lookback, a_atr, d_umbral, h_barras)

    regimen_alcista = close > ind["ma_larga"]
    barra_bajista = close < open_
    dos_bajistas = barra_bajista & barra_bajista.shift(1)
    disparo = dos_bajistas & (ind["caida_en_atr"] > d_umbral)

    entries_raw = regimen_alcista & disparo
    entries_raw = entries_raw.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    max_l_prev = ind["max_l_prev"]

    en_posicion = False
    barras_en_pos = 0
    nivel_salida = np.nan

    idx = df.index
    entries_arr = entries_raw.to_numpy()
    max_l_prev_arr = max_l_prev.to_numpy()
    close_arr = close.to_numpy()

    entries_out = np.zeros(n, dtype=bool)
    exits_out = np.zeros(n, dtype=bool)

    for i in range(n):
        if not en_posicion:
            if entries_arr[i] and i + 1 < n:
                nivel = max_l_prev_arr[i]
                if not np.isnan(nivel):
                    entries_out[i + 1] = True
                    en_posicion = True
                    barras_en_pos = 0
                    nivel_salida = nivel
        else:
            barras_en_pos += 1
            if close_arr[i] > nivel_salida or barras_en_pos >= h_barras:
                exits_out[i] = True
                en_posicion = False
                nivel_salida = np.nan
                barras_en_pos = 0

    entries = pd.Series(entries_out, index=idx)
    exits = pd.Series(exits_out, index=idx)

    return entries, exits