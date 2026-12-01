import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_tendencia": (100, 300, "int"),
    "n_retroceso": (10, 40, "int"),
    "n_atr": (7, 28, "int"),
    "k_atr": (1.0, 4.0, "float"),
    "hold_max": (10, 60, "int"),
}


def indicators(df, n_tendencia, n_retroceso, n_atr, k_atr, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_tendencia = close.rolling(n_tendencia, min_periods=n_tendencia).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(n_atr, min_periods=n_atr).mean()

    max_retroceso_prev = high.shift(1).rolling(n_retroceso, min_periods=n_retroceso).max()

    distancia_atr = (max_retroceso_prev - close) / atr

    out = pd.DataFrame(index=df.index)
    out["sma_tendencia"] = sma_tendencia
    out["atr"] = atr
    out["max_retroceso_prev"] = max_retroceso_prev
    out["distancia_atr"] = distancia_atr
    return out


def generate_signals(df, n_tendencia, n_retroceso, n_atr, k_atr, hold_max):
    close = df["close"]
    open_ = df["open"]

    ind = indicators(df, n_tendencia, n_retroceso, n_atr, k_atr, hold_max)
    sma_tendencia = ind["sma_tendencia"]
    max_retroceso_prev = ind["max_retroceso_prev"]
    distancia_atr = ind["distancia_atr"]

    regimen_alcista = close > sma_tendencia
    dislocacion_profunda = distancia_atr >= k_atr
    giro_confirmado = close > open_

    valid = sma_tendencia.notna() & max_retroceso_prev.notna() & distancia_atr.notna()

    entries = regimen_alcista & dislocacion_profunda & giro_confirmado & valid
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    objetivo_recuperacion = np.nan

    close_vals = close.values
    sma_vals = sma_tendencia.values
    max_retroceso_vals = max_retroceso_prev.values
    entries_vals = entries.values
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            barras_en_pos = i - entry_idx
            salida_objetivo = (
                not np.isnan(objetivo_recuperacion) and close_vals[i] > objetivo_recuperacion
            )
            salida_regimen = (
                not np.isnan(sma_vals[i]) and close_vals[i] < sma_vals[i]
            )
            salida_tiempo = barras_en_pos >= hold_max

            if salida_objetivo or salida_regimen or salida_tiempo:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1
                objetivo_recuperacion = np.nan
                continue

        if not in_position and entries_vals[i]:
            in_position = True
            entry_idx = i
            objetivo_recuperacion = max_retroceso_vals[i]

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits