import pandas as pd
import numpy as np

PARAM_SPACE = {
    "fast_ma": (5, 20, "int"),
    "slow_ma": (15, 60, "int"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, fast_ma, slow_ma, hold_max):
    close = df["close"]

    fast_sma = close.rolling(fast_ma).mean()
    slow_sma = close.rolling(slow_ma).mean()
    trend_sma = close.rolling(slow_ma * 3).mean()

    # Proxy de carry acumulado: pendiente lenta positiva cuando la media
    # lenta está por encima de la media de referencia (slow_ma*3), medida
    # solo con barras ya cerradas (shift(1)).
    slow_sma_prev = slow_sma.shift(1)
    trend_sma_prev = trend_sma.shift(1)
    carry_proxy = slow_sma_prev - trend_sma_prev

    bar_return = close.pct_change()
    bar_return_prev = bar_return.shift(1)

    close_prev = close.shift(1)
    fast_sma_prev = fast_sma.shift(1)
    pullback = close_prev - fast_sma_prev

    out = pd.DataFrame(index=df.index)
    out["fast_sma"] = fast_sma
    out["slow_sma"] = slow_sma
    out["trend_sma"] = trend_sma
    out["carry_proxy"] = carry_proxy
    out["bar_return_prev"] = bar_return_prev
    out["pullback"] = pullback
    return out


def generate_signals(df, fast_ma, slow_ma, hold_max):
    close = df["close"]
    n = len(df)

    ind = indicators(df, fast_ma, slow_ma, hold_max)

    carry_positive = ind["carry_proxy"] > 0
    weak_pullback = ind["pullback"] < 0
    negative_bar = ind["bar_return_prev"] < 0

    entry_condition = carry_positive & weak_pullback & negative_bar
    entry_condition = entry_condition.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    entry_vals = entry_condition.values
    close_vals = close.values
    fast_sma_vals = ind["fast_sma"].values

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            cross_up = (
                not np.isnan(fast_sma_vals[i])
                and close_vals[i] > fast_sma_vals[i]
            )
            if cross_up or bars_in_trade >= hold_max:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0
        else:
            if entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0

    return entries, exits