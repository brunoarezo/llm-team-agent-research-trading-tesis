import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "lookback": (3, 20, "int"),
    "k_entrada": (1.0, 3.5, "float"),
    "ma_n": (5, 40, "int"),
    "hold_max": (5, 60, "int"),
}


def _atr(df, atr_n):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(atr_n, min_periods=atr_n).mean()


def indicators(df, atr_n, lookback, k_entrada, ma_n, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    atr = _atr(df, atr_n)
    desplazamiento = (close - close.shift(lookback)) / atr
    ma = close.rolling(ma_n, min_periods=ma_n).mean()
    rango = high - low
    rango_prev = rango.shift(1)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["desplazamiento"] = desplazamiento
    out["ma"] = ma
    out["rango"] = rango
    out["rango_prev"] = rango_prev
    return out


def generate_signals(df, atr_n, lookback, k_entrada, ma_n, hold_max):
    close = df["close"]
    ind = indicators(df, atr_n, lookback, k_entrada, ma_n, hold_max)

    desplazamiento_prev = ind["desplazamiento"].shift(1)
    rango_agotandose = ind["rango"].shift(1) < ind["rango_prev"].shift(1)

    entry_cond = (desplazamiento_prev < -k_entrada) & rango_agotandose
    entry_cond = entry_cond.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    ma = ind["ma"]

    for i in range(n):
        if not in_position:
            if entry_cond.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            exit_signal = False
            if not pd.isna(ma.iloc[i]) and close.iloc[i] > ma.iloc[i]:
                exit_signal = True
            if bars_in_trade >= hold_max:
                exit_signal = True
            if exit_signal:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0

    return entries, exits