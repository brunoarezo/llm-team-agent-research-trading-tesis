import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (0, 5, "int"),
    "tendencia_n": (10, 60, "int"),
    "hold_bars": (2, 12, "int"),
    "stop_atr": (0.5, 4.0, "float"),
    "atr_n": (10, 40, "int"),
}


def indicators(df, hora_entrada, tendencia_n, hold_bars, stop_atr, atr_n):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_tendencia = close.rolling(tendencia_n, min_periods=tendencia_n).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    hora = df.index.hour
    es_hora_entrada = pd.Series(hora == hora_entrada, index=df.index)

    tendencia_alcista = close.shift(1) > sma_tendencia.shift(1)

    out = pd.DataFrame(
        {
            "sma_tendencia": sma_tendencia,
            "atr": atr,
            "hora": pd.Series(hora, index=df.index),
            "es_hora_entrada": es_hora_entrada,
            "tendencia_alcista": tendencia_alcista,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_entrada, tendencia_n, hold_bars, stop_atr, atr_n):
    ind = indicators(df, hora_entrada, tendencia_n, hold_bars, stop_atr, atr_n)

    close = df["close"]
    low = df["low"]

    entries = (ind["es_hora_entrada"] & ind["tendencia_alcista"]).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    atr_vals = ind["atr"].to_numpy()
    low_vals = low.to_numpy()
    close_vals = close.to_numpy()

    for i in entry_idx:
        atr_i = atr_vals[i]
        if np.isnan(atr_i):
            continue
        stop_level = low_vals[i] - stop_atr * atr_i

        time_exit_idx = i + hold_bars
        limit = min(time_exit_idx, n - 1)

        stop_hit_idx = None
        for j in range(i + 1, limit + 1):
            if close_vals[j] < stop_level:
                stop_hit_idx = j
                break

        if stop_hit_idx is not None:
            exits.iloc[stop_hit_idx] = True
        elif time_exit_idx <= n - 1:
            exits.iloc[time_exit_idx] = True
        else:
            exits.iloc[n - 1] = True

    return entries, exits