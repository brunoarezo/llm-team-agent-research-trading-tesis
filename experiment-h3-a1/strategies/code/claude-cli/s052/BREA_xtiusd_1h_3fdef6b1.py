import pandas as pd
import numpy as np

PARAM_SPACE = {
    "canal_n": (10, 60, "int"),
    "vol_n": (10, 60, "int"),
    "vol_mult": (0.8, 2.5, "float"),
    "salida_n": (3, 20, "int"),
    "stop_atr": (1.0, 5.0, "float"),
}


def indicators(df, canal_n, vol_n, vol_mult, salida_n, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    # Máximo de canal_n barras previas (excluye la barra en curso)
    donchian_high = high.rolling(canal_n).max().shift(1)
    # Mínimo de salida_n barras previas (excluye la barra en curso)
    donchian_low_exit = low.rolling(salida_n).min().shift(1)

    # Media de volumen de vol_n barras previas (excluye la barra en curso)
    vol_media = volume.rolling(vol_n).mean().shift(1)
    vol_ratio = volume / vol_media

    # ATR de 14 barras (usa datos hasta la barra actual, sin adelantar información)
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr14 = tr.rolling(14).mean()

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_low_exit"] = donchian_low_exit
    out["vol_media"] = vol_media
    out["vol_ratio"] = vol_ratio
    out["atr14"] = atr14
    out["vol_mult_umbral"] = vol_mult
    out["stop_atr_dist"] = atr14 * stop_atr
    return out


def generate_signals(df, canal_n, vol_n, vol_mult, salida_n, stop_atr):
    ind = indicators(df, canal_n, vol_n, vol_mult, salida_n, stop_atr)
    close = df["close"]

    breakout = close > ind["donchian_high"]
    vol_confirm = ind["vol_ratio"] > vol_mult
    entries = (breakout & vol_confirm).fillna(False)

    exit_channel = close < ind["donchian_low_exit"]

    # Stop de volatilidad: distancia desde el precio de entrada más reciente
    entry_price = close.where(entries).ffill()
    atr_dist = ind["stop_atr_dist"]
    stop_level = entry_price - atr_dist.where(entries).ffill()
    exit_stop = close < stop_level

    exits = (exit_channel | exit_stop).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits