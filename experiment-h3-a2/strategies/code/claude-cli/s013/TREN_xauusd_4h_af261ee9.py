import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "L_weeks": (6, 20, "int"),
    "short_ma": (10, 40, "int"),
    "bars_per_week": (30, 42, "int"),
}


def indicators(df, L_weeks, short_ma, bars_per_week):
    close = df["close"]

    lookback_bars = int(L_weeks * bars_per_week)

    # Retorno de las últimas L semanas medido cierre a cierre sobre barras ya cerradas.
    # close.shift(1) asegura que el cierre "actual" usado como referencia base es el de
    # la barra previa ya cerrada, evitando usar el cierre en formación.
    closed_close = close.shift(1)
    momentum_return = closed_close / closed_close.shift(lookback_bars) - 1.0

    # Media móvil corta de los cierres ya cerrados (confirmación de tendencia corta).
    short_mean = closed_close.rolling(window=short_ma, min_periods=short_ma).mean()

    out = pd.DataFrame(index=df.index)
    out["momentum_return"] = momentum_return
    out["closed_close"] = closed_close
    out["short_mean"] = short_mean
    out["above_short_mean"] = closed_close - short_mean

    return out


def generate_signals(df, L_weeks, short_ma, bars_per_week):
    ind = indicators(df, L_weeks, short_ma, bars_per_week)

    momentum_positive = ind["momentum_return"] > 0
    above_mean = ind["above_short_mean"] > 0

    long_condition = momentum_positive & above_mean

    entries = long_condition & (~long_condition.shift(1).fillna(False))
    exits = (~long_condition) & (long_condition.shift(1).fillna(False))

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits