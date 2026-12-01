import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "dia1": (0, 4, "int"),        # dia principal (0=lunes ... 4=viernes)
    "hora_entrada": (0, 23, "int"),
    "ret_n": (2, 20, "int"),
    "hold_bars": (2, 24, "int"),
    "tp_atr": (0.5, 4.0, "float"),
}


def _atr(df, n):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(n, min_periods=n).mean()


def indicators(df, dia1, hora_entrada, ret_n, hold_bars, tp_atr):
    close = df["close"]

    # Retorno acumulado de las ret_n barras previas ya cerradas
    ret_prev = (close.shift(1) / close.shift(1 + ret_n)) - 1.0

    # ATR de referencia (calculado con datos hasta la barra previa cerrada)
    atr_n = 14
    atr = _atr(df, atr_n).shift(1)

    dow = df.index.dayofweek.to_series(index=df.index)
    hour = df.index.hour.to_series(index=df.index)

    es_dia = (dow == dia1)
    es_hora = (hour == hora_entrada)

    out = pd.DataFrame(index=df.index)
    out["ret_prev"] = ret_prev
    out["atr"] = atr
    out["es_dia"] = es_dia.astype(float)
    out["es_hora"] = es_hora.astype(float)
    return out


def generate_signals(df, dia1, hora_entrada, ret_n, hold_bars, tp_atr):
    close = df["close"]
    ind = indicators(df, dia1, hora_entrada, ret_n, hold_bars, tp_atr)

    ret_prev = ind["ret_prev"]
    atr_entry = ind["atr"]

    condicion_calendario = (ind["es_dia"] == 1.0) & (ind["es_hora"] == 1.0)
    condicion_descuento = ret_prev < 0.0

    entries = (condicion_calendario & condicion_descuento).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_vals = close.to_numpy(dtype=float)
    atr_vals = atr_entry.to_numpy(dtype=float)

    for i in entry_idx:
        entry_price = close_vals[i]
        atr_i = atr_vals[i]
        if not np.isfinite(atr_i) or not np.isfinite(entry_price):
            exit_i = min(i + hold_bars, n - 1)
            exits.iloc[exit_i] = True
            continue

        tp_price = entry_price + tp_atr * atr_i
        exit_i = min(i + hold_bars, n - 1)

        limit = min(i + hold_bars, n - 1)
        for j in range(i + 1, limit + 1):
            if close_vals[j] >= tp_price:
                exit_i = j
                break

        exits.iloc[exit_i] = True

    return entries, exits