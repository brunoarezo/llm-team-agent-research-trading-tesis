import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_entrada": (20, 80, "int"),
    "n_salida": (10, 50, "int"),
    "atr_periodo": (10, 30, "int"),
    "stop_atr": (1.5, 5.0, "float"),
}


def indicators(df, n_entrada, n_salida, atr_periodo, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    canal_alto_entrada = high.rolling(n_entrada).max().shift(1)
    canal_bajo_salida = low.rolling(n_salida).min().shift(1)

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_periodo).mean()

    out = pd.DataFrame(index=df.index)
    out["canal_alto_entrada"] = canal_alto_entrada
    out["canal_bajo_salida"] = canal_bajo_salida
    out["atr"] = atr
    return out


def generate_signals(df, n_entrada, n_salida, atr_periodo, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    canal_alto_entrada = high.rolling(n_entrada).max().shift(1)
    canal_bajo_salida = low.rolling(n_salida).min().shift(1)

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_periodo).mean()

    entries = close > canal_alto_entrada
    entries = entries.fillna(False)

    n = len(df)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.values
    canal_bajo_vals = canal_bajo_salida.values
    atr_vals = atr.values
    entries_vals = entries.values

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan

    for i in range(n):
        if in_position:
            canal_exit = (not np.isnan(canal_bajo_vals[i])) and close_vals[i] < canal_bajo_vals[i]
            stop_exit = False
            if not np.isnan(entry_atr):
                perdida_abierta = entry_price - close_vals[i]
                stop_exit = perdida_abierta > stop_atr * entry_atr
            if canal_exit or stop_exit:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
        else:
            if entries_vals[i]:
                in_position = True
                entry_price = close_vals[i]
                entry_atr = atr_vals[i]

    exits = pd.Series(exits, index=df.index)

    return entries, exits