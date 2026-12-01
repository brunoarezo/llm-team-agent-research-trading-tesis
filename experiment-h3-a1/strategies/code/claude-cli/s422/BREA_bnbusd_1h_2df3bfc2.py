import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_canal": (10, 100, "int"),
    "mult_actividad": (0.5, 3.0, "float"),
    "max_rango": (1.0, 5.0, "float"),
    "ventana_salida": (8, 48, "int"),
    "stop_atr": (1.0, 4.0, "float"),
}


def indicators(df, ventana_canal, mult_actividad, max_rango, ventana_salida, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    canal_max = close.shift(1).rolling(ventana_canal).max()
    canal_min_salida = close.shift(1).rolling(ventana_salida).min()

    vol_med = volume.shift(1).rolling(ventana_canal).mean()

    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(ventana_canal).mean()

    media_corta = close.rolling(ventana_canal).mean()
    media_larga = close.rolling(4 * ventana_canal).mean()

    out = pd.DataFrame(index=df.index)
    out["canal_max"] = canal_max
    out["canal_min_salida"] = canal_min_salida
    out["vol_med"] = vol_med
    out["atr"] = atr
    out["rango_actual"] = tr
    out["media_corta"] = media_corta
    out["media_larga"] = media_larga

    return out


def generate_signals(df, ventana_canal, mult_actividad, max_rango, ventana_salida, stop_atr):
    close = df["close"]
    volume = df["volume"]

    ind = indicators(df, ventana_canal, mult_actividad, max_rango, ventana_salida, stop_atr)

    cond_ruptura = close > ind["canal_max"]
    cond_actividad = volume > (mult_actividad * ind["vol_med"])
    cond_estructura = ind["media_corta"] > ind["media_larga"]
    cond_no_climax = ind["rango_actual"] < (max_rango * ind["atr"])

    entries = cond_ruptura & cond_actividad & cond_estructura & cond_no_climax
    entries = entries.fillna(False)

    cond_trailing = close < ind["canal_min_salida"]

    entry_price = close.where(entries).ffill()
    cond_stop = close < (entry_price - stop_atr * ind["atr"])

    exits = (cond_trailing | cond_stop).fillna(False)

    return entries, exits