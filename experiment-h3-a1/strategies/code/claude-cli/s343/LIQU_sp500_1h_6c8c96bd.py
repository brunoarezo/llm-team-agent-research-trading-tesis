import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (5, 30, "int"),
    "frac_recup": (0.3, 0.8, "float"),
    "mult_rango": (1.0, 3.0, "float"),
    "atr_len": (5, 30, "int"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, lookback, frac_recup, mult_rango, atr_len, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    # Minimo y maximo de las `lookback` barras PREVIAS (excluye la barra actual)
    min_prev = low.shift(1).rolling(lookback, min_periods=lookback).min()
    max_prev = high.shift(1).rolling(lookback, min_periods=lookback).max()

    # True Range y ATR (basado en datos hasta la barra actual, sin lookahead)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()

    rango = high - low
    # Posicion del cierre dentro del rango de la barra [0, 1]
    pos_cierre = (close - low) / rango.replace(0, np.nan)

    barrido = low < min_prev
    recuperado = pos_cierre > frac_recup
    rango_violento = rango >= (mult_rango * atr)

    out = pd.DataFrame(
        {
            "min_prev": min_prev,
            "max_prev": max_prev,
            "atr": atr,
            "rango": rango,
            "pos_cierre": pos_cierre,
            "barrido": barrido.astype(float),
            "recuperado": recuperado.astype(float),
            "rango_violento": rango_violento.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, lookback, frac_recup, mult_rango, atr_len, hold_max):
    ind = indicators(df, lookback, frac_recup, mult_rango, atr_len, hold_max)

    condicion = (
        (ind["min_prev"].notna())
        & (df["low"] < ind["min_prev"])
        & (ind["pos_cierre"] > frac_recup)
        & (ind["rango"] >= (mult_rango * ind["atr"]))
    )

    entries = condicion.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    close = df["close"].values
    max_prev_vals = ind["max_prev"].values

    in_position = False
    entry_idx = -1
    target = np.nan

    for i in range(n):
        if in_position:
            barras_en_pos = i - entry_idx
            if close[i] > target or barras_en_pos >= hold_max:
                exits.iloc[i] = True
                in_position = False

        if not in_position and entries.iloc[i]:
            # Evitar reabrir en la misma barra en que se cierra
            if not exits.iloc[i]:
                in_position = True
                entry_idx = i
                target = max_prev_vals[i]

    return entries, exits