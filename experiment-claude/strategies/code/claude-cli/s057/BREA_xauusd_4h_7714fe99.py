import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_canal": (20, 120, "int"),
    "n_filtro": (30, 150, "int"),
    "n_salida": (5, 40, "int"),
    "stop_atr": (1.5, 6.0, "float"),
}


def indicators(df, n_canal, n_filtro, n_salida, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    canal_max = high.rolling(n_canal).max().shift(1)
    filtro_sma = close.rolling(n_filtro).mean()
    salida_min = low.rolling(n_salida).min().shift(1)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr20 = tr.rolling(20).mean()

    out = pd.DataFrame(index=df.index)
    out["canal_max"] = canal_max
    out["filtro_sma"] = filtro_sma
    out["salida_min"] = salida_min
    out["atr20"] = atr20
    return out


def generate_signals(df, n_canal, n_filtro, n_salida, stop_atr):
    ind = indicators(df, n_canal, n_filtro, n_salida, stop_atr)
    close = df["close"]

    ruptura = close > ind["canal_max"]
    sobre_filtro = close > ind["filtro_sma"]
    entries = (ruptura & sobre_filtro).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    precio_entrada = np.nan
    salida_min_vals = ind["salida_min"].to_numpy()
    atr_vals = ind["atr20"].to_numpy()
    close_vals = close.to_numpy()
    entries_vals = entries.to_numpy()

    for i in range(n):
        if not en_posicion:
            if entries_vals[i]:
                en_posicion = True
                precio_entrada = close_vals[i]
        else:
            trailing_stop = salida_min_vals[i]
            atr_stop = (
                precio_entrada - stop_atr * atr_vals[i]
                if not np.isnan(atr_vals[i])
                else np.nan
            )

            salir = False
            if not np.isnan(trailing_stop) and close_vals[i] < trailing_stop:
                salir = True
            if not np.isnan(atr_stop) and close_vals[i] < atr_stop:
                salir = True

            if salir:
                exits.iloc[i] = True
                en_posicion = False
                precio_entrada = np.nan

    return entries, exits