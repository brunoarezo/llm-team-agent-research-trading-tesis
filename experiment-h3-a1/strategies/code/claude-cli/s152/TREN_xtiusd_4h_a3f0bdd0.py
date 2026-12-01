import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_rapida": (5, 30, "int"),
    "ma_lenta": (20, 100, "int"),
    "atr_n": (5, 30, "int"),
    "atr_mult": (1.5, 6.0, "float"),
}


def indicators(df, ma_rapida, ma_lenta, atr_n, atr_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ema_rapida = close.ewm(span=ma_rapida, adjust=False).mean()
    ema_lenta = close.ewm(span=ma_lenta, adjust=False).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.ewm(span=atr_n, adjust=False).mean()

    diff = ema_rapida - ema_lenta

    out = pd.DataFrame(index=df.index)
    out["ema_rapida"] = ema_rapida
    out["ema_lenta"] = ema_lenta
    out["diff"] = diff
    out["atr"] = atr
    return out


def generate_signals(df, ma_rapida, ma_lenta, atr_n, atr_mult):
    close = df["close"]

    ind = indicators(df, ma_rapida, ma_lenta, atr_n, atr_mult)
    ema_rapida = ind["ema_rapida"]
    ema_lenta = ind["ema_lenta"]
    atr = ind["atr"]

    diff = ema_rapida - ema_lenta
    diff_prev = diff.shift(1)

    cruce_arriba = (diff > 0) & (diff_prev <= 0)
    cruce_abajo = (diff < 0) & (diff_prev >= 0)

    entries = cruce_arriba & (close > ema_rapida) & (close > ema_lenta)
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    max_precio = np.nan

    close_vals = close.values
    atr_vals = atr.values
    entries_vals = entries.values
    cruce_abajo_vals = cruce_abajo.fillna(False).values
    exits_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            if close_vals[i] > max_precio:
                max_precio = close_vals[i]

            trailing_stop = max_precio - atr_mult * atr_vals[i]
            salida_cruce = cruce_abajo_vals[i]
            salida_trailing = close_vals[i] < trailing_stop

            if salida_cruce or salida_trailing:
                exits_vals[i] = True
                in_position = False
                max_precio = np.nan
                continue

        if (not in_position) and entries_vals[i]:
            in_position = True
            max_precio = close_vals[i]

    exits = pd.Series(exits_vals, index=df.index)

    return entries, exits