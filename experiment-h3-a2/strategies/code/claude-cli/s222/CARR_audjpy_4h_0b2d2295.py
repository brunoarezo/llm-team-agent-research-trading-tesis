import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_n": (5, 30, "int"),
    "lookback": (50, 300, "int"),
    "pct_bajo": (0.05, 0.40, "float"),
    "pct_alto": (0.60, 0.95, "float"),
    "ma_n": (10, 100, "int"),
}


def indicators(df, vol_n, lookback, pct_bajo, pct_alto, ma_n):
    close = df["close"]

    # Retornos logarítmicos barra a barra (solo usan close actual y anterior).
    log_ret = np.log(close / close.shift(1))

    # Volatilidad realizada: desviación típica de los retornos de las últimas
    # vol_n barras cerradas.
    realized_vol = log_ret.rolling(vol_n).std()

    # Percentil rolling de la volatilidad actual dentro de las últimas
    # `lookback` observaciones de volatilidad realizada. Para cada barra,
    # compara el valor de esa barra (último elemento de la ventana, x[-1])
    # únicamente contra observaciones pasadas de la propia ventana: no hay
    # información futura involucrada.
    vol_pct_rank = realized_vol.rolling(lookback, min_periods=lookback).apply(
        lambda x: np.mean(x <= x[-1]), raw=True
    )

    # Media móvil de tendencia del cruce.
    ma = close.rolling(ma_n).mean()

    out = pd.DataFrame(
        {
            "log_ret": log_ret,
            "realized_vol": realized_vol,
            "vol_pct_rank": vol_pct_rank,
            "ma": ma,
        },
        index=df.index,
    )
    return out


def generate_signals(df, vol_n, lookback, pct_bajo, pct_alto, ma_n):
    ind = indicators(df, vol_n, lookback, pct_bajo, pct_alto, ma_n)
    close = df["close"]

    # Entrada: volatilidad realizada contraída (percentil bajo) y precio por
    # encima de su media móvil -> se cobra carry solo mientras el cruce no
    # está en descomposición.
    entries = (ind["vol_pct_rank"] <= pct_bajo) & (close > ind["ma"])

    # Salida: expansión de volatilidad (percentil alto) o ruptura de la
    # tendencia que sostiene el carry.
    exits = (ind["vol_pct_rank"] >= pct_alto) | (close < ind["ma"])

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits