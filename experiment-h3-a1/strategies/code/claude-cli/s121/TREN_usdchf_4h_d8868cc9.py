import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_rapida": (5, 30, "int"),
    "n_lenta": (20, 80, "int"),
    "vol_n": (10, 40, "int"),
    "stop_n": (10, 60, "int"),
}


def indicators(df, n_rapida, n_lenta, vol_n, stop_n):
    close = df["close"]

    ma_rapida = close.rolling(n_rapida).mean()
    ma_lenta = close.rolling(n_lenta).mean()

    returns = close.pct_change()
    vol = returns.rolling(vol_n).std()
    vol_mediana = vol.rolling(100).median()

    stop_min = df["low"].rolling(stop_n).min()

    out = pd.DataFrame(index=df.index)
    out["ma_rapida"] = ma_rapida
    out["ma_lenta"] = ma_lenta
    out["vol"] = vol
    out["vol_mediana"] = vol_mediana
    out["stop_min"] = stop_min
    return out


def generate_signals(df, n_rapida, n_lenta, vol_n, stop_n):
    ind = indicators(df, n_rapida, n_lenta, vol_n, stop_n)

    close = df["close"]

    ma_rapida = ind["ma_rapida"]
    ma_lenta = ind["ma_lenta"]
    vol = ind["vol"]
    vol_mediana = ind["vol_mediana"]
    stop_min = ind["stop_min"]

    ma_rapida_prev = ma_rapida.shift(1)
    ma_lenta_prev = ma_lenta.shift(1)

    cruce_alcista = (ma_rapida_prev <= ma_lenta_prev) & (ma_rapida > ma_lenta)
    cruce_bajista = (ma_rapida_prev >= ma_lenta_prev) & (ma_rapida < ma_lenta)

    regimen_volatil = vol > vol_mediana

    entradas = cruce_alcista & regimen_volatil

    salida_stop = close < stop_min.shift(1)

    salidas = cruce_bajista | salida_stop

    entradas = entradas.fillna(False)
    salidas = salidas.fillna(False)

    return entradas, salidas