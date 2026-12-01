import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (6, 24, "int"),
    "rango_mult": (1.0, 2.0, "float"),
    "atr_len": (20, 60, "int"),
    "hold_max": (3, 12, "int"),
}


def indicators(df, lookback, rango_mult, atr_len, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    atr = true_range.rolling(atr_len, min_periods=atr_len).mean()

    # Minimo de 'lookback' barras cerradas ANTERIORES a la barra actual
    # (excluye la barra actual -> shift(1) sobre el rolling min).
    nivel_L = low.rolling(lookback, min_periods=lookback).min().shift(1)

    threshold = rango_mult * atr

    ruptura = (low < nivel_L).astype(float)
    fallo = (close > nivel_L).astype(float)
    rango_violento = (true_range > threshold).astype(float)

    out = pd.DataFrame(
        {
            "nivel_L": nivel_L,
            "atr": atr,
            "true_range": true_range,
            "threshold": threshold,
            "ruptura": ruptura,
            "fallo_ruptura": fallo,
            "rango_violento": rango_violento,
        },
        index=df.index,
    )
    # hold_max no altera el calculo continuo de indicadores, solo la logica
    # de salida en generate_signals; se declara igualmente para cumplir el
    # contrato de firmas idénticas entre ambas funciones.
    out["hold_max_ref"] = float(hold_max)
    return out


def generate_signals(df, lookback, rango_mult, atr_len, hold_max):
    ind = indicators(df, lookback, rango_mult, atr_len, hold_max)

    nivel_L = ind["nivel_L"]
    true_range = ind["true_range"]
    atr = ind["atr"]

    ruptura = low_break = df["low"] < nivel_L
    fallo = df["close"] > nivel_L
    rango_ok = true_range > (rango_mult * atr)

    cond = (ruptura & fallo & rango_ok).fillna(False)

    n = len(df)
    cond_arr = cond.to_numpy(copy=True)
    close_arr = df["close"].to_numpy(copy=True)
    high_arr = df["high"].to_numpy(copy=True)
    low_arr = df["low"].to_numpy(copy=True)

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    entry_high = np.nan
    entry_low = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            if close_arr[i] > entry_high:
                exits_arr[i] = True
                in_position = False
            elif close_arr[i] < entry_low:
                exits_arr[i] = True
                in_position = False
            elif bars_held >= hold_max:
                exits_arr[i] = True
                in_position = False

        if (not in_position) and cond_arr[i]:
            entries_arr[i] = True
            in_position = True
            entry_idx = i
            entry_high = high_arr[i]
            entry_low = low_arr[i]

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits