import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_lookback": (5, 30, "int"),
    "rechazo_min": (0.4, 0.9, "float"),
    "rango_mult": (1.0, 3.0, "float"),
    "hold_max": (3, 40, "int"),
}


def indicators(df, n_lookback, rechazo_min, rango_mult, hold_max):
    low = df["low"]
    high = df["high"]
    close = df["close"]

    rango_barra = high - low
    rango_barra_safe = rango_barra.replace(0.0, np.nan)

    # minimo de las N barras previas, sin incluir la barra actual
    min_prev_n = low.shift(1).rolling(window=n_lookback, min_periods=n_lookback).min()

    # posicion del cierre dentro del rango de la propia barra
    pos_cierre = (close - low) / rango_barra_safe

    # ATR simple de las ultimas N barras (excluyendo la barra actual)
    atr_n = rango_barra.shift(1).rolling(window=n_lookback, min_periods=n_lookback).mean()
    atr_n_safe = atr_n.replace(0.0, np.nan)

    rango_relativo = rango_barra / atr_n_safe

    barrido = (low < min_prev_n).astype(float)
    rechazo_ok = (pos_cierre > rechazo_min).astype(float)
    rango_ok = (rango_relativo > rango_mult).astype(float)

    out = pd.DataFrame(index=df.index)
    out["min_prev_n"] = min_prev_n
    out["pos_cierre"] = pos_cierre
    out["atr_n"] = atr_n
    out["rango_relativo"] = rango_relativo
    out["barrido"] = barrido
    out["rechazo_ok"] = rechazo_ok
    out["rango_ok"] = rango_ok
    out["patron"] = barrido * rechazo_ok * rango_ok
    return out


def generate_signals(df, n_lookback, rechazo_min, rango_mult, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    n = len(df)

    ind = indicators(df, n_lookback, rechazo_min, rango_mult, hold_max)
    patron = ind["patron"].fillna(0.0) > 0.5

    # La condicion se evalua en la barra t (cerrada); la entrada se dispara
    # en la apertura de la barra t+1 -> desplazamos la señal una posicion.
    entradas = patron.shift(1).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entradas_arr = entradas.to_numpy()
    high_arr = high.to_numpy(dtype=float)
    low_arr = low.to_numpy(dtype=float)
    close_arr = close.to_numpy(dtype=float)

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    entry_high = np.nan
    entry_low = np.nan
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            hit_target = close_arr[i] > entry_high
            hit_stop = close_arr[i] < entry_low
            hit_time = bars_in_trade >= hold_max
            if hit_target or hit_stop or hit_time:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1
                bars_in_trade = 0
            continue

        if entradas_arr[i]:
            # la barra de entrada es la barra t (la que formo el patron),
            # cuyos high/low de referencia son los de la barra anterior (i-1)
            entries_arr[i] = True
            in_position = True
            entry_idx = i - 1
            entry_high = high_arr[i - 1]
            entry_low = low_arr[i - 1]
            bars_in_trade = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits