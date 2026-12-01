import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_entrada": (5, 14, "int"),
    "pre_bars": (2, 8, "int"),
    "hold_bars": (2, 10, "int"),
    "take_r": (0.5, 3.0, "float"),
    "atr_periodo": (5, 30, "int"),
}


def indicators(df, hora_entrada, pre_bars, hold_bars, take_r, atr_periodo):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ret_prebars = close.pct_change(periods=pre_bars)

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(window=atr_periodo, min_periods=atr_periodo).mean()

    hora = pd.Series(df.index.hour, index=df.index)
    dow = pd.Series(df.index.dayofweek, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["ret_prebars"] = ret_prebars
    out["atr"] = atr
    out["hora"] = hora
    out["dow"] = dow
    return out


def generate_signals(df, hora_entrada, pre_bars, hold_bars, take_r, atr_periodo):
    ind = indicators(df, hora_entrada, pre_bars, hold_bars, take_r, atr_periodo)
    close = df["close"]

    hora = ind["hora"]
    dow = ind["dow"]
    ret_prebars = ind["ret_prebars"]
    atr = ind["atr"]

    es_hora = hora == hora_entrada
    es_dia_central = dow.isin([1, 2])  # martes=1, miercoles=2
    presion_bajista = ret_prebars < 0

    entries = (es_hora & es_dia_central & presion_bajista).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_arr = close.to_numpy()
    atr_arr = atr.to_numpy()

    for i in entry_idx:
        atr_ref = atr_arr[i]
        if not np.isfinite(atr_ref) or atr_ref <= 0:
            exit_i = min(i + hold_bars, n - 1)
            exits.iloc[exit_i] = True
            continue

        entry_price = close_arr[i]
        limite = min(i + hold_bars, n - 1)
        exit_i = limite

        for j in range(i + 1, limite + 1):
            ret_acum = (close_arr[j] - entry_price) / entry_price
            if ret_acum >= take_r * (atr_ref / entry_price):
                exit_i = j
                break

        exits.iloc[exit_i] = True

    return entries, exits