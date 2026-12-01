import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (20, 80, "int"),
    "pendiente_n": (5, 25, "int"),
    "salida_n": (1, 6, "int"),
    "atr_stop": (1.5, 5.0, "float"),
}


def indicators(df, ma_n, pendiente_n, salida_n, atr_stop):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma = close.rolling(ma_n).mean()
    ma_prev = ma.shift(pendiente_n)
    pendiente = ma - ma_prev

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14).mean()

    low_prev = low.shift(1)

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["pendiente"] = pendiente
    out["atr"] = atr
    out["low_prev"] = low_prev
    out["close_vs_ma"] = close - ma
    out["low_vs_ma"] = low - ma
    return out


def generate_signals(df, ma_n, pendiente_n, salida_n, atr_stop):
    close = df["close"]
    low = df["low"]

    ind = indicators(df, ma_n, pendiente_n, salida_n, atr_stop)
    ma = ind["ma"]
    pendiente = ind["pendiente"]
    atr = ind["atr"]
    low_prev = ind["low_prev"]

    tendencia_ok = pendiente > 0
    close_sobre_ma = close > ma
    toco_ma = low <= ma
    primer_toque = low_prev > ma.shift(1)

    entries = (tendencia_ok & close_sobre_ma & toco_ma & primer_toque).fillna(False)

    close_bajo_ma = (close < ma).fillna(False)
    dias_bajo_ma = close_bajo_ma.rolling(salida_n).sum()
    salida_por_media = (dias_bajo_ma >= salida_n).fillna(False)

    entry_price = close.where(entries).ffill()
    entry_atr = atr.where(entries).ffill()
    stop_price = entry_price - atr_stop * entry_atr
    salida_por_stop = (close < stop_price).fillna(False)

    exits = salida_por_media | salida_por_stop

    return entries, exits