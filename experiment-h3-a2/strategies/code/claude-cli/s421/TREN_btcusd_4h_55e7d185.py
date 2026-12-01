import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_rapida": (10, 100, "int"),
    "ma_lenta": (120, 700, "int"),
    "atr_len": (10, 80, "int"),
    "mult_confirm": (0.0, 2.5, "float"),
    "mult_salida": (-1.5, 0.75, "float"),
}


def indicators(df, ma_rapida, ma_lenta, atr_len, mult_confirm, mult_salida):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    ma_rapida_s = close.rolling(ma_rapida, min_periods=ma_rapida).mean()
    ma_lenta_s = close.rolling(ma_lenta, min_periods=ma_lenta).mean()

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()

    separacion_atr = (close - ma_lenta_s) / atr

    out = pd.DataFrame(index=df.index)
    out["ma_rapida"] = ma_rapida_s
    out["ma_lenta"] = ma_lenta_s
    out["atr"] = atr
    out["separacion_atr"] = separacion_atr
    out["alineacion"] = ma_rapida_s - ma_lenta_s
    return out


def generate_signals(df, ma_rapida, ma_lenta, atr_len, mult_confirm, mult_salida):
    ind = indicators(df, ma_rapida, ma_lenta, atr_len, mult_confirm, mult_salida)
    close = df["close"]

    alineado = ind["ma_rapida"] > ind["ma_lenta"]
    sobre_rapida = close > ind["ma_rapida"]
    separacion_suficiente = ind["separacion_atr"] >= mult_confirm

    entries = alineado & sobre_rapida & separacion_suficiente
    entries = entries.fillna(False)

    bajo_rapida = close < ind["ma_rapida"]
    separacion_rota = ind["separacion_atr"] < mult_salida

    exits = bajo_rapida & separacion_rota
    exits = exits.fillna(False)

    return entries, exits