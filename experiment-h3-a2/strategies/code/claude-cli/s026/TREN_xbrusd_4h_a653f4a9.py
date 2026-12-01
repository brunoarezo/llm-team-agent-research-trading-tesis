import pandas as pd
import numpy as np

PARAM_SPACE = {
    "canal": (60, 200, "int"),
    "umbral_alto": (0.6, 0.9, "float"),
    "ma_periodo": (20, 100, "int"),
}


def indicators(df, canal, umbral_alto, ma_periodo):
    high_max = df["high"].rolling(canal).max()
    low_min = df["low"].rolling(canal).min()
    rango = high_max - low_min

    pos = (df["close"] - low_min) / rango.replace(0, np.nan)
    pos = pos.clip(lower=0.0, upper=1.0)

    ma = df["close"].rolling(ma_periodo).mean()

    out = pd.DataFrame(index=df.index)
    out["pos"] = pos
    out["high_max"] = high_max
    out["low_min"] = low_min
    out["ma"] = ma
    return out


def generate_signals(df, canal, umbral_alto, ma_periodo):
    ind = indicators(df, canal, umbral_alto, ma_periodo)

    pos = ind["pos"]
    ma = ind["ma"]

    entries = (pos > umbral_alto) & (df["close"] > ma)
    exits = (pos < 0.5) | (df["close"] < ma)

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits