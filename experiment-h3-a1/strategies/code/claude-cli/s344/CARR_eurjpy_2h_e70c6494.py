import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_tendencia": (20, 80, "int"),
    "n_atr": (7, 30, "int"),
    "retro_min": (0.1, 1.5, "float"),
    "retro_max": (1.5, 4.0, "float"),
    "hold_max": (10, 80, "int"),
}


def indicators(df, n_tendencia, n_atr, retro_min, retro_max, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_tendencia = close.rolling(n_tendencia).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(n_atr).mean()

    max_close_n = close.rolling(n_tendencia).max()

    retro_atr = (max_close_n - close) / atr

    out = pd.DataFrame(index=df.index)
    out["sma_tendencia"] = sma_tendencia
    out["atr"] = atr
    out["max_close_n"] = max_close_n
    out["retro_atr"] = retro_atr
    out["retro_min"] = retro_min
    out["retro_max"] = retro_max
    return out


def generate_signals(df, n_tendencia, n_atr, retro_min, retro_max, hold_max):
    close = df["close"]
    open_ = df["open"]

    ind = indicators(df, n_tendencia, n_atr, retro_min, retro_max, hold_max)
    sma_tendencia = ind["sma_tendencia"]
    max_close_n = ind["max_close_n"]
    retro_atr = ind["retro_atr"]

    tendencia_alcista = close > sma_tendencia
    retroceso_acotado = (retro_atr >= retro_min) & (retro_atr <= retro_max)
    reanudacion = close > open_

    entries = (tendencia_alcista & retroceso_acotado & reanudacion).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_vals = close.to_numpy()
    sma_vals = sma_tendencia.to_numpy()
    max_close_vals = max_close_n.to_numpy()

    for i in entry_idx:
        max_close_ref = max_close_vals[i]
        limite = min(n - 1, i + hold_max)
        for j in range(i + 1, limite + 1):
            condicion_breakout = close_vals[j] > max_close_ref
            condicion_tendencia_rota = (
                not np.isnan(sma_vals[j]) and close_vals[j] < sma_vals[j]
            )
            condicion_hold = j == limite
            if condicion_breakout or condicion_tendencia_rota or condicion_hold:
                exits.iloc[j] = True
                break

    return entries, exits