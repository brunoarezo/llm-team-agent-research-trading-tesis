import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "pct_thr": (0.10, 0.40, "float"),
    "donchian_n": (10, 60, "int"),
    "lookback": (30, 150, "int"),
    "hold_max": (5, 40, "int"),
}


def _atr(df, atr_n):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    return atr


def indicators(df, atr_n, pct_thr, donchian_n, lookback, hold_max):
    atr = _atr(df, atr_n)

    # percentil del ATR actual dentro de los ultimos `lookback` valores (sin mirar al futuro)
    atr_pct_rank = atr.rolling(lookback, min_periods=lookback).apply(
        lambda x: (x <= x[-1]).mean(), raw=True
    )

    # mediana movil del ATR sobre `lookback` barras, usada como umbral de salida
    atr_median = atr.rolling(lookback, min_periods=lookback).median()

    # media movil del cierre sobre `atr_n` barras, usada como referencia de salida
    close_mean = df["close"].rolling(atr_n, min_periods=atr_n).mean()

    # maximo de Donchian de las `donchian_n` barras PREVIAS (excluye la barra actual)
    donchian_high = df["high"].shift(1).rolling(donchian_n, min_periods=donchian_n).max()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_pct_rank"] = atr_pct_rank
    out["atr_median"] = atr_median
    out["close_mean"] = close_mean
    out["donchian_high"] = donchian_high
    return out


def generate_signals(df, atr_n, pct_thr, donchian_n, lookback, hold_max):
    ind = indicators(df, atr_n, pct_thr, donchian_n, lookback, hold_max)

    compression = ind["atr_pct_rank"] <= pct_thr
    breakout = df["close"] > ind["donchian_high"]

    entries = (compression & breakout).fillna(False)

    exit_condition = (
        (ind["atr"] > ind["atr_median"]) & (df["close"] < ind["close_mean"])
    ).fillna(False)

    entries_arr = entries.to_numpy()
    exit_cond_arr = exit_condition.to_numpy()
    n = len(df)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0
    for i in range(n):
        if in_position:
            bars_held += 1
            if exit_cond_arr[i] or bars_held >= hold_max:
                exits[i] = True
                in_position = False
                bars_held = 0
        if not in_position and entries_arr[i]:
            in_position = True
            bars_held = 0

    exits = pd.Series(exits, index=df.index)

    return entries, exits