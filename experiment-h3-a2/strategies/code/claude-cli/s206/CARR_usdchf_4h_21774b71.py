import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (10, 60, "int"),
    "estructura_n": (10, 60, "int"),
    "atr_n": (7, 28, "int"),
    "salida_atr": (0.5, 4.0, "float"),
}


def indicators(df, ma_n, estructura_n, atr_n, salida_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma = close.rolling(ma_n, min_periods=ma_n).mean()

    # Mínimo de las `estructura_n` barras PREVIAS (excluye la barra actual)
    low_prev = low.shift(1)
    estructura_min = low_prev.rolling(estructura_n, min_periods=estructura_n).min()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    dist_ma_atr = (close - ma) / atr

    out = pd.DataFrame(
        {
            "ma": ma,
            "estructura_min": estructura_min,
            "atr": atr,
            "dist_ma_atr": dist_ma_atr,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ma_n, estructura_n, atr_n, salida_atr):
    ind = indicators(df, ma_n, estructura_n, atr_n, salida_atr)

    close = df["close"]
    low = df["low"]

    estructura_intacta = low >= ind["estructura_min"]
    sobre_media = close > ind["ma"]

    entries = sobre_media & estructura_intacta & ind["ma"].notna() & ind["estructura_min"].notna()
    entries = entries.fillna(False)

    ruptura_estructura = close < ind["estructura_min"]
    caida_bajo_media_atr = ind["dist_ma_atr"] < -salida_atr

    exits = (ruptura_estructura | caida_bajo_media_atr) & ind["estructura_min"].notna() & ind["atr"].notna()
    exits = exits.fillna(False)

    return entries, exits