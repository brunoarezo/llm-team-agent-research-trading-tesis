import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (10, 60, "int"),
    "atr_n": (5, 30, "int"),
    "k": (1.0, 4.0, "float"),
    "hora_ini": (5, 9, "int"),
    "ventana": (1, 4, "int"),
}


def indicators(df, ma_n, atr_n, k, hora_ini, ventana):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma = close.rolling(ma_n, min_periods=ma_n).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    lower_band = ma - k * atr
    deviation = (close - ma) / atr.replace(0, np.nan)

    hour = df.index.hour
    hora_fin = (hora_ini + ventana) % 24
    if hora_ini < hora_fin:
        in_window = (hour >= hora_ini) & (hour < hora_fin)
    else:
        in_window = (hour >= hora_ini) | (hour < hora_fin)
    in_window = pd.Series(in_window, index=df.index)

    out = pd.DataFrame(
        {
            "ma": ma,
            "atr": atr,
            "lower_band": lower_band,
            "deviation": deviation,
            "in_window": in_window.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, ma_n, atr_n, k, hora_ini, ventana):
    ind = indicators(df, ma_n, atr_n, k, hora_ini, ventana)

    close = df["close"]
    open_ = df["open"]

    extended_down = close < ind["lower_band"]
    in_window = ind["in_window"] > 0.5
    bullish_bar = close > open_

    entries = (extended_down & in_window & bullish_bar).fillna(False)

    valid = ind["ma"].notna() & ind["atr"].notna()
    entries = entries & valid

    exits = (close >= ind["ma"]).fillna(False)

    return entries, exits