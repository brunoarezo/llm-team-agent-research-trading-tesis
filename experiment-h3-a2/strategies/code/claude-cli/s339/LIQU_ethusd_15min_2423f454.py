import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (20, 80, "int"),
    "recuperacion_min": (0.3, 0.7, "float"),
    "rango_mult": (1.0, 3.0, "float"),
    "hold_bars": (4, 12, "int"),
    "atr_period": (10, 30, "int"),
}


def indicators(df, lookback, recuperacion_min, rango_mult, hold_bars, atr_period):
    eps = 1e-9

    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_period, min_periods=atr_period).mean()

    rolling_min_low = df["low"].shift(1).rolling(window=lookback, min_periods=lookback).min()

    rango_barra = df["high"] - df["low"]
    recuperacion = (df["close"] - df["low"]) / (rango_barra + eps)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["rolling_min_low"] = rolling_min_low
    out["rango_barra"] = rango_barra
    out["recuperacion"] = recuperacion
    out["low_break"] = df["low"] - rolling_min_low
    out["rango_vs_atr"] = rango_barra - rango_mult * atr

    return out


def generate_signals(df, lookback, recuperacion_min, rango_mult, hold_bars, atr_period):
    ind = indicators(df, lookback, recuperacion_min, rango_mult, hold_bars, atr_period)

    condicion_low = df["low"] < ind["rolling_min_low"]
    condicion_recuperacion = ind["recuperacion"] > recuperacion_min
    condicion_rango = ind["rango_barra"] > rango_mult * ind["atr"]

    señal = condicion_low & condicion_recuperacion & condicion_rango
    señal = señal.fillna(False)

    entradas = señal.shift(1).fillna(False).astype(bool)

    n = len(df)
    salidas = pd.Series(False, index=df.index)

    high_señal = df["high"].where(señal)
    high_señal_prev = high_señal.shift(1)

    entry_idx = np.flatnonzero(entradas.to_numpy())

    close_arr = df["close"].to_numpy()
    high_signal_arr = high_señal_prev.to_numpy()

    for i in entry_idx:
        limite_tiempo = min(i + hold_bars, n - 1)
        nivel = high_signal_arr[i]
        salida_idx = limite_tiempo
        if not np.isnan(nivel):
            for j in range(i, limite_tiempo + 1):
                if close_arr[j] > nivel:
                    salida_idx = j
                    break
        salidas.iloc[salida_idx] = True

    entradas = entradas.astype(bool)
    salidas = salidas.astype(bool)

    return entradas, salidas