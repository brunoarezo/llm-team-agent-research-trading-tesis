import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (14, 21, "int"),
    "hold_bars": (6, 16, "int"),
    "atr_n": (4, 12, "int"),
    "lookback": (30, 120, "int"),
    "ma_n": (10, 60, "int"),
}


def indicators(df, hora_entrada, hold_bars, atr_n, lookback, ma_n):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    atr = true_range.rolling(window=atr_n, min_periods=atr_n).mean()
    atr_mediana = atr.rolling(window=lookback, min_periods=lookback).median()

    ma = close.rolling(window=ma_n, min_periods=ma_n).mean()

    hora = df.index.hour
    es_hora_entrada = pd.Series(hora == hora_entrada, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["true_range"] = true_range
    out["atr"] = atr
    out["atr_mediana"] = atr_mediana
    out["ma"] = ma
    out["es_hora_entrada"] = es_hora_entrada
    return out


def generate_signals(df, hora_entrada, hold_bars, atr_n, lookback, ma_n):
    ind = indicators(df, hora_entrada, hold_bars, atr_n, lookback, ma_n)

    atr_prev = ind["atr"].shift(1)
    atr_mediana_prev = ind["atr_mediana"].shift(1)
    close_prev = df["close"].shift(1)
    ma_prev = ind["ma"].shift(1)

    sesion_contenida = atr_prev < atr_mediana_prev
    por_encima_ma = close_prev > ma_prev

    entries = ind["es_hora_entrada"] & sesion_contenida & por_encima_ma
    entries = entries.fillna(False)

    n = len(df)
    idx_pos = np.arange(n)
    es_hora_arr = ind["es_hora_entrada"].to_numpy()

    salida_tiempo = np.zeros(n, dtype=bool)
    entry_positions = idx_pos[entries.to_numpy()]
    for pos in entry_positions:
        objetivo = pos + hold_bars
        if objetivo < n:
            salida_tiempo[objetivo] = True

    salida_ma = (df["close"] < ind["ma"]).fillna(False).to_numpy()

    exits = pd.Series(salida_tiempo, index=df.index) | pd.Series(salida_ma, index=df.index)

    return entries, exits