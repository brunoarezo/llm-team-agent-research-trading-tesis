import pandas as pd
import numpy as np

PARAM_SPACE = {
    "canal_n": (40, 80, "int"),
    "salida_n": (10, 30, "int"),
    "vol_n": (10, 40, "int"),
    "mult_vol": (1.0, 2.5, "float"),
    "stop_atr": (1.5, 4.0, "float"),
}


def indicators(df, canal_n, salida_n, vol_n, mult_vol, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    canal_alto = close.shift(1).rolling(canal_n).max()
    canal_bajo = close.shift(1).rolling(salida_n).min()

    vol_media = volume.rolling(vol_n).mean()

    rango = (high - low).rolling(20).mean()

    out = pd.DataFrame(index=df.index)
    out["canal_alto"] = canal_alto
    out["canal_bajo"] = canal_bajo
    out["vol_media"] = vol_media
    out["vol_umbral"] = mult_vol * vol_media
    out["rango_medio"] = rango
    out["stop_dist"] = stop_atr * rango
    return out


def generate_signals(df, canal_n, salida_n, vol_n, mult_vol, stop_atr):
    close = df["close"]
    volume = df["volume"]

    ind = indicators(df, canal_n, salida_n, vol_n, mult_vol, stop_atr)

    ruptura = close > ind["canal_alto"]
    filtro_vol = volume > ind["vol_umbral"]
    entries = (ruptura & filtro_vol).fillna(False)

    entry_price = close.where(entries).ffill()
    stop_nivel = entry_price - ind["stop_dist"]

    salida_canal = close < ind["canal_bajo"]
    salida_stop = close < stop_nivel

    exits = (salida_canal | salida_stop).fillna(False)

    return entries, exits