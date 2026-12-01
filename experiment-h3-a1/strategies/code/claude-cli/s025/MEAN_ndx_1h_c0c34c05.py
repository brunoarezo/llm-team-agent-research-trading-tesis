import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_look": (150, 320, "int"),
    "pctl_entrada": (0.05, 0.30, "float"),
    "pctl_salida": (0.45, 0.80, "float"),
    "n_salida": (10, 60, "int"),
    "hold_max": (20, 120, "int"),
}


def indicators(df, n_look, pctl_entrada, pctl_salida, n_salida, hold_max):
    rango_bajo = df["low"].rolling(n_look, min_periods=n_look).min()
    rango_alto = df["high"].rolling(n_look, min_periods=n_look).max()
    denom = (rango_alto - rango_bajo).replace(0.0, np.nan)
    pos = (df["close"] - rango_bajo) / denom
    sma_salida = df["close"].rolling(n_salida, min_periods=n_salida).mean()

    out = pd.DataFrame(index=df.index)
    out["rango_bajo"] = rango_bajo
    out["rango_alto"] = rango_alto
    out["pos"] = pos
    out["sma_salida"] = sma_salida
    return out


def generate_signals(df, n_look, pctl_entrada, pctl_salida, n_salida, hold_max):
    ind = indicators(df, n_look, pctl_entrada, pctl_salida, n_salida, hold_max)
    pos = ind["pos"]
    sma_salida = ind["sma_salida"]
    close = df["close"]

    estabilizacion = close > close.shift(1)

    entries = (pos < pctl_entrada) & estabilizacion & pos.notna() & estabilizacion.notna()
    entries = entries.fillna(False)

    salida_pos = pos > pctl_salida
    salida_sma = (close > sma_salida) & (close.shift(1) <= sma_salida.shift(1))
    salida_pos = salida_pos.fillna(False)
    salida_sma = salida_sma.fillna(False)

    exits_base = (salida_pos | salida_sma)

    n = len(df)
    entries_arr = entries.to_numpy()
    exits_base_arr = exits_base.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    in_pos = False
    bars_in_pos = 0
    for i in range(n):
        if in_pos:
            bars_in_pos += 1
            if exits_base_arr[i] or bars_in_pos >= hold_max:
                exits_arr[i] = True
                in_pos = False
                bars_in_pos = 0
        if not in_pos and entries_arr[i] and not exits_arr[i]:
            in_pos = True
            bars_in_pos = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits