import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_ef": (5, 30, "int"),
    "ef_min": (0.2, 0.8, "float"),
    "n_tendencia": (10, 100, "int"),
    "n_salida": (5, 40, "int"),
}


def indicators(df, n_ef, ef_min, n_tendencia, n_salida):
    close = df["close"]

    net_change = close.diff(n_ef)
    abs_net_change = net_change.abs()
    bar_travel = close.diff().abs()
    total_travel = bar_travel.rolling(window=n_ef, min_periods=n_ef).sum()

    efficiency = abs_net_change / total_travel.replace(0.0, np.nan)

    ma_trend = close.rolling(window=n_tendencia, min_periods=n_tendencia).mean()
    ma_salida = close.rolling(window=n_salida, min_periods=n_salida).mean()

    out = pd.DataFrame(index=df.index)
    out["efficiency"] = efficiency
    out["net_change"] = net_change
    out["ma_trend"] = ma_trend
    out["ma_salida"] = ma_salida
    return out


def generate_signals(df, n_ef, ef_min, n_tendencia, n_salida):
    close = df["close"]
    ind = indicators(df, n_ef, ef_min, n_tendencia, n_salida)

    efficiency = ind["efficiency"]
    net_change = ind["net_change"]
    ma_trend = ind["ma_trend"]
    ma_salida = ind["ma_salida"]

    entries = (
        (efficiency >= ef_min)
        & (net_change > 0)
        & (close > ma_trend)
    ).fillna(False)

    exits = (
        (close < ma_salida)
        | (efficiency < (ef_min / 2.0))
    ).fillna(False)

    return entries, exits