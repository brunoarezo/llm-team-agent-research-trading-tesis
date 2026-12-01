import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "exp_rango": (1.0, 3.0, "float"),
    "contr_rango": (0.2, 0.9, "float"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, atr_n, exp_rango, contr_rango, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rango = high - low

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    rango_prev = rango.shift(1)
    close_prev = close.shift(1)
    open_prev = df["open"].shift(1)
    low_prev = low.shift(1)
    high_prev = high.shift(1)

    barra_prev_negativa = close_prev < open_prev
    rango_prev_expandido = rango_prev > (exp_rango * atr.shift(1))
    rango_actual_contraido = rango < (contr_rango * rango_prev)
    close_sostiene = close >= low_prev

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["atr"] = atr
    out["rango_prev"] = rango_prev
    out["barra_prev_negativa"] = barra_prev_negativa.astype(float)
    out["rango_prev_expandido"] = rango_prev_expandido.astype(float)
    out["rango_actual_contraido"] = rango_actual_contraido.astype(float)
    out["close_sostiene"] = close_sostiene.astype(float)
    out["high_prev"] = high_prev
    out["low_prev"] = low_prev

    return out


def generate_signals(df, atr_n, exp_rango, contr_rango, hold_bars):
    ind = indicators(df, atr_n, exp_rango, contr_rango, hold_bars)

    condicion = (
        (ind["barra_prev_negativa"] > 0)
        & (ind["rango_prev_expandido"] > 0)
        & (ind["rango_actual_contraido"] > 0)
        & (ind["close_sostiene"] > 0)
    )
    condicion = condicion.fillna(False)

    entries = condicion.copy()

    close = df["close"]
    low = df["low"]
    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())

    for i in entry_idx:
        objetivo = ind["high_prev"].iloc[i]
        stop = ind["low_prev"].iloc[i]

        if pd.isna(objetivo) or pd.isna(stop):
            continue

        limite = min(i + hold_bars, n - 1)
        salida_idx = limite

        for j in range(i + 1, limite + 1):
            c = close.iloc[j]
            if pd.isna(c):
                continue
            if c >= objetivo or c <= stop:
                salida_idx = j
                break

        exits.iloc[salida_idx] = True

    return entries, exits