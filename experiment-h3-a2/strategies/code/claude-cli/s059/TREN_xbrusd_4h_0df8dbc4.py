import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entrada_n": (10, 50, "int"),
    "salida_n": (5, 40, "int"),
    "stop_atr": (1.5, 6.0, "float"),
}


def indicators(df, entrada_n, salida_n, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    canal_alto_entrada = high.shift(1).rolling(entrada_n).max()
    canal_bajo_salida = low.shift(1).rolling(salida_n).min()

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(20).mean()

    out = pd.DataFrame(index=df.index)
    out["canal_alto_entrada"] = canal_alto_entrada
    out["canal_bajo_salida"] = canal_bajo_salida
    out["atr"] = atr
    return out


def generate_signals(df, entrada_n, salida_n, stop_atr):
    close = df["close"]
    ind = indicators(df, entrada_n, salida_n, stop_atr)

    canal_alto_entrada = ind["canal_alto_entrada"]
    canal_bajo_salida = ind["canal_bajo_salida"]
    atr = ind["atr"]

    entries = close > canal_alto_entrada
    canal_break_exit = close < canal_bajo_salida

    entries = entries.fillna(False)
    canal_break_exit = canal_break_exit.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    en_posicion = False
    precio_entrada = np.nan
    stop_nivel = np.nan

    close_vals = close.values
    atr_vals = atr.values
    entries_vals = entries.values
    canal_break_vals = canal_break_exit.values
    exits_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        if not en_posicion:
            if entries_vals[i]:
                en_posicion = True
                precio_entrada = close_vals[i]
                atr_actual = atr_vals[i]
                if np.isnan(atr_actual):
                    atr_actual = 0.0
                stop_nivel = precio_entrada - stop_atr * atr_actual
        else:
            salida_canal = canal_break_vals[i]
            salida_stop = close_vals[i] < stop_nivel
            if salida_canal or salida_stop:
                exits_vals[i] = True
                en_posicion = False
                precio_entrada = np.nan
                stop_nivel = np.nan

    exits = pd.Series(exits_vals, index=df.index)

    return entries, exits