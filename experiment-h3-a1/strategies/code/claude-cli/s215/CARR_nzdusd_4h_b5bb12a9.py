import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_largo": (80, 300, "int"),
    "n_corto": (10, 40, "int"),
    "n_atr": (5, 30, "int"),
    "k_atr": (0.2, 2.0, "float"),
}


def indicators(df, n_largo, n_corto, n_atr, k_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_largo = close.rolling(n_largo, min_periods=n_largo).mean()
    sma_corto = close.rolling(n_corto, min_periods=n_corto).mean()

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

    dist_a_corto = sma_corto - close
    umbral_profundidad = k_atr * atr

    estructura_intacta = close > sma_largo
    retroceso_somero = (close < sma_corto) & (dist_a_corto < umbral_profundidad)

    out = pd.DataFrame(index=df.index)
    out["sma_largo"] = sma_largo
    out["sma_corto"] = sma_corto
    out["atr"] = atr
    out["dist_a_corto"] = dist_a_corto
    out["umbral_profundidad"] = umbral_profundidad
    out["estructura_intacta"] = estructura_intacta
    out["retroceso_somero"] = retroceso_somero

    return out


def generate_signals(df, n_largo, n_corto, n_atr, k_atr):
    ind = indicators(df, n_largo, n_corto, n_atr, k_atr)
    close = df["close"]

    entries = (
        ind["estructura_intacta"]
        & (close < ind["sma_corto"])
        & (ind["dist_a_corto"] < ind["umbral_profundidad"])
    ).fillna(False)

    salida_reversion = close > ind["sma_corto"]
    salida_estructural = close < ind["sma_largo"]

    exits = (salida_reversion | salida_estructural).fillna(False)

    return entries, exits