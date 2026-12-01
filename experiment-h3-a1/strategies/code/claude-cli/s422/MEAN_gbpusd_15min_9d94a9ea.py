import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (20, 64, "int"),
    "atr_len": (14, 30, "int"),
    "z_entrada": (1.5, 3.0, "float"),
    "z_salida": (0.0, 1.0, "float"),
    "hold_max": (4, 14, "int"),
}


def indicators(df, lookback, atr_len, z_entrada, z_salida, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    equilibrio = close.rolling(lookback, min_periods=lookback).median()

    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()

    atr_safe = atr.replace(0, np.nan)
    z = (close - equilibrio) / atr_safe

    punto_medio = (high + low) / 2.0

    out = pd.DataFrame(index=df.index)
    out["equilibrio"] = equilibrio
    out["atr"] = atr
    out["z"] = z
    out["punto_medio"] = punto_medio
    return out


def generate_signals(df, lookback, atr_len, z_entrada, z_salida, hold_max):
    ind = indicators(df, lookback, atr_len, z_entrada, z_salida, hold_max)
    z = ind["z"]
    close = df["close"]
    punto_medio = ind["punto_medio"]

    valido = z.notna()

    cond_extremo = (z < -z_entrada) & valido
    cond_absorcion = close > punto_medio
    entry_signal = cond_extremo & cond_absorcion

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_pos = False
    bars_in_pos = 0

    entry_vals = entry_signal.values
    z_vals = z.values
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_pos:
            if entry_vals[i]:
                entries_arr[i] = True
                in_pos = True
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            zi = z_vals[i]
            cond_retorno = (not np.isnan(zi)) and (zi > -z_salida)
            cond_tiempo = bars_in_pos >= hold_max
            if cond_retorno or cond_tiempo:
                exits_arr[i] = True
                in_pos = False
                bars_in_pos = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits