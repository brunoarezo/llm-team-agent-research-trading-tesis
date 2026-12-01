import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "k_rango": (1.0, 3.0, "float"),
    "q_cierre": (0.15, 0.45, "float"),
    "hold_bars": (3, 30, "int"),
}


def indicators(df, atr_n, k_rango, q_cierre, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    rango = (high - low).replace(0, np.nan)
    pos_cierre = (close - low) / rango

    es_choque = (
        (close < open_)
        & (tr > k_rango * atr)
        & (pos_cierre <= q_cierre)
    ).fillna(False)

    ma_atr = close.rolling(atr_n, min_periods=atr_n).mean()

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr"] = atr
    out["pos_cierre"] = pos_cierre
    out["es_choque"] = es_choque
    out["ma_atr"] = ma_atr
    return out


def generate_signals(df, atr_n, k_rango, q_cierre, hold_bars):
    ind = indicators(df, atr_n, k_rango, q_cierre, hold_bars)
    es_choque = ind["es_choque"]
    ma_atr = ind["ma_atr"]

    n = len(df)
    low = df["low"].values
    close = df["close"].values
    open_ = df["open"].values

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    choque_idx = np.flatnonzero(es_choque.values)

    in_position = False
    entry_idx = None
    stop_low = None

    # Construir entradas: barra de choque en i, barra intermedia i+1 (no debe
    # hacer nuevo mínimo bajo el low de la barra de choque), entrada en la
    # apertura de la barra i+2.
    entry_candidates = {}
    for i in choque_idx:
        j = i + 1  # barra intermedia
        k = i + 2  # barra de entrada (apertura)
        if k >= n:
            continue
        if low[j] < low[i]:
            continue  # hubo continuación bajista -> se descarta
        entry_candidates[k] = low[i]  # min de la barra de choque para invalidacion

    for t in range(n):
        if not in_position:
            if t in entry_candidates:
                entries[t] = True
                in_position = True
                entry_idx = t
                stop_low = entry_candidates[t]
            continue

        # gestion de salida, evaluada con datos ya cerrados en t
        bars_held = t - entry_idx
        salida = False

        if not np.isnan(ma_atr.values[t]) and close[t] > ma_atr.values[t]:
            salida = True
        if bars_held >= hold_bars:
            salida = True
        if close[t] < stop_low:
            salida = True

        if salida:
            exits[t] = True
            in_position = False
            entry_idx = None
            stop_low = None

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits