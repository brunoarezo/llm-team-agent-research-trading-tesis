import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_rapida": (5, 30, "int"),
    "n_lenta": (20, 80, "int"),
    "n_vol": (5, 40, "int"),
    "n_stop": (5, 40, "int"),
}


def indicators(df, n_rapida, n_lenta, n_vol, n_stop):
    close = df["close"]
    volume = df["volume"]

    ma_rapida = close.rolling(n_rapida).mean()
    ma_lenta = close.rolling(n_lenta).mean()

    vol_prev = volume.shift(1)
    vol_media_prev = volume.shift(1).rolling(n_vol).mean()

    stop_low = low_min_prev(df["low"], n_stop)

    out = pd.DataFrame(index=df.index)
    out["ma_rapida"] = ma_rapida
    out["ma_lenta"] = ma_lenta
    out["diff_ma"] = ma_rapida - ma_lenta
    out["vol_prev"] = vol_prev
    out["vol_media_prev"] = vol_media_prev
    out["stop_low"] = stop_low
    return out


def low_min_prev(low, n_stop):
    return low.shift(1).rolling(n_stop).min()


def generate_signals(df, n_rapida, n_lenta, n_vol, n_stop):
    ind = indicators(df, n_rapida, n_lenta, n_vol, n_stop)

    ma_rapida = ind["ma_rapida"]
    ma_lenta = ind["ma_lenta"]

    cruce_arriba = (ma_rapida > ma_lenta) & (ma_rapida.shift(1) <= ma_lenta.shift(1))
    cruce_abajo = (ma_rapida < ma_lenta) & (ma_rapida.shift(1) >= ma_lenta.shift(1))

    filtro_participacion = ind["vol_prev"] > ind["vol_media_prev"]

    entries = cruce_arriba & filtro_participacion

    stop_hit = df["close"] < ind["stop_low"]

    exits = cruce_abajo | stop_hit

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits