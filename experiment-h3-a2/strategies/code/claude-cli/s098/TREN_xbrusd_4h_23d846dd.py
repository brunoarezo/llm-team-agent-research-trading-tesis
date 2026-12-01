import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "entry_n": (10, 60, "int"),
    "exit_m": (5, 40, "int"),
    "atr_periodo": (5, 30, "int"),
    "atr_mult": (1.5, 6.0, "float"),
}


def indicators(df, entry_n, exit_m, atr_periodo, atr_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    canal_entrada_max = high.shift(1).rolling(window=entry_n, min_periods=entry_n).max()
    canal_salida_min = low.shift(1).rolling(window=exit_m, min_periods=exit_m).min()

    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(window=atr_periodo, min_periods=atr_periodo).mean()

    out = pd.DataFrame(index=df.index)
    out["canal_entrada_max"] = canal_entrada_max
    out["canal_salida_min"] = canal_salida_min
    out["atr"] = atr
    out["atr_stop_dist"] = atr * atr_mult
    return out


def generate_signals(df, entry_n, exit_m, atr_periodo, atr_mult):
    close = df["close"]
    ind = indicators(df, entry_n, exit_m, atr_periodo, atr_mult)

    canal_entrada_max = ind["canal_entrada_max"]
    canal_salida_min = ind["canal_salida_min"]
    stop_dist = ind["atr_stop_dist"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    max_desde_entrada = np.nan

    close_vals = close.values
    entrada_max_vals = canal_entrada_max.values
    salida_min_vals = canal_salida_min.values
    stop_dist_vals = stop_dist.values

    for i in range(n):
        c = close_vals[i]

        if not en_posicion:
            if (not np.isnan(entrada_max_vals[i])) and c > entrada_max_vals[i]:
                entries.iloc[i] = True
                en_posicion = True
                max_desde_entrada = c
        else:
            if c > max_desde_entrada:
                max_desde_entrada = c

            salir_canal = (not np.isnan(salida_min_vals[i])) and c < salida_min_vals[i]

            salir_stop = False
            if not np.isnan(stop_dist_vals[i]):
                nivel_stop = max_desde_entrada - stop_dist_vals[i]
                salir_stop = c < nivel_stop

            if salir_canal or salir_stop:
                exits.iloc[i] = True
                en_posicion = False
                max_desde_entrada = np.nan

    return entries, exits