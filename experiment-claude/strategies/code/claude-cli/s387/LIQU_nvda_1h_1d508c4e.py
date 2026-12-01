import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_lookback": (5, 30, "int"),
    "mult_rango": (1.1, 3.0, "float"),
    "mult_vol": (1.1, 3.0, "float"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, n_lookback, mult_rango, mult_vol, hold_bars):
    low = df["low"]
    high = df["high"]
    close = df["close"]
    volume = df["volume"]

    rng = high - low
    rango_medio = rng.rolling(20).mean()
    vol_medio = volume.rolling(20).mean()

    min_lookback = low.rolling(n_lookback).min()

    es_minimo_periodo = (low <= min_lookback)
    punto_medio = low + 0.5 * rng
    cierre_recuperado = close - punto_medio
    ratio_rango = rng / rango_medio
    ratio_vol = volume / vol_medio

    out = pd.DataFrame(index=df.index)
    out["rango"] = rng
    out["rango_medio"] = rango_medio
    out["vol_medio"] = vol_medio
    out["min_lookback"] = min_lookback
    out["es_minimo_periodo"] = es_minimo_periodo
    out["cierre_recuperado"] = cierre_recuperado
    out["ratio_rango"] = ratio_rango
    out["ratio_vol"] = ratio_vol
    out["punto_medio"] = punto_medio

    return out


def generate_signals(df, n_lookback, mult_rango, mult_vol, hold_bars):
    ind = indicators(df, n_lookback, mult_rango, mult_vol, hold_bars)

    cond_minimo = ind["es_minimo_periodo"]
    cond_cierre = ind["cierre_recuperado"] > 0
    cond_rango = ind["ratio_rango"] > mult_rango
    cond_vol = ind["ratio_vol"] > mult_vol

    señal = cond_minimo & cond_cierre & cond_rango & cond_vol
    señal = señal.fillna(False)

    entries = señal.shift(1).fillna(False).astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    high_values = df["high"].to_numpy()
    señal_high = np.full(n, np.nan)
    idx_entries = np.flatnonzero(entries.to_numpy())

    for i in idx_entries:
        # La barra de señal es la anterior a la entrada (i-1)
        signal_bar_idx = i - 1
        if signal_bar_idx < 0:
            continue
        signal_high = high_values[signal_bar_idx]

        limite = min(i + hold_bars, n - 1)
        salida_idx = limite  # por defecto, salida por tiempo

        for j in range(i, limite + 1):
            if df["close"].iloc[j] > signal_high:
                salida_idx = j
                break

        exits.iloc[salida_idx] = True

    return entries, exits