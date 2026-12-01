import pandas as pd
import numpy as np

PARAM_SPACE = {
    "tendencia_n": (30, 120, "int"),
    "retro_n": (5, 20, "int"),
    "retro_k": (0.3, 2.0, "float"),
    "hold_max": (10, 60, "int"),
}


def indicators(df, tendencia_n, retro_n, retro_k, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_tendencia = close.rolling(tendencia_n).mean()
    mitad = max(int(tendencia_n // 2), 1)
    sma_tendencia_prev = sma_tendencia.shift(mitad)
    sma_creciente = sma_tendencia - sma_tendencia_prev

    tr1 = high - low
    tr2 = (high - close.shift(1)).abs()
    tr3 = (low - close.shift(1)).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()

    # máximo de las últimas retro_n barras, excluyendo la barra actual
    max_retro = high.shift(1).rolling(retro_n).max()

    distancia_al_max = max_retro - close
    distancia_en_atr = distancia_al_max / atr

    out = pd.DataFrame(index=df.index)
    out["sma_tendencia"] = sma_tendencia
    out["sma_creciente"] = sma_creciente
    out["atr"] = atr
    out["max_retro"] = max_retro
    out["distancia_en_atr"] = distancia_en_atr
    return out


def generate_signals(df, tendencia_n, retro_n, retro_k, hold_max):
    close = df["close"]
    ind = indicators(df, tendencia_n, retro_n, retro_k, hold_max)

    tendencia_activa = (close > ind["sma_tendencia"]) & (ind["sma_creciente"] > 0)
    retroceso_superficial = (ind["distancia_en_atr"] >= retro_k) & (close > ind["sma_tendencia"])

    entries_raw = tendencia_activa & retroceso_superficial
    entries_raw = entries_raw.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0
    nivel_recuperacion = np.nan

    close_vals = close.values
    sma_vals = ind["sma_tendencia"].values
    max_retro_vals = ind["max_retro"].values
    entries_raw_vals = entries_raw.values

    for i in range(n):
        if not in_position:
            if entries_raw_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0
                nivel_recuperacion = max_retro_vals[i]
        else:
            bars_in_trade += 1
            salida = False
            if not np.isnan(sma_vals[i]) and close_vals[i] < sma_vals[i]:
                salida = True
            elif not np.isnan(nivel_recuperacion) and close_vals[i] > nivel_recuperacion:
                salida = True
            elif bars_in_trade >= hold_max:
                salida = True

            if salida:
                exits.iloc[i] = True
                in_position = False
                nivel_recuperacion = np.nan

    return entries, exits