import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_largo": (40, 170, "int"),
    "sma_rapido": (6, 25, "int"),
    "lookback_max": (10, 35, "int"),
    "pullback_atr": (0.6, 2.2, "float"),
    "hold_max": (8, 45, "int"),
}


def indicators(df, sma_largo, sma_rapido, lookback_max, pullback_atr, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_largo_s = close.rolling(sma_largo, min_periods=sma_largo).mean()
    sma_rapido_s = close.rolling(sma_rapido, min_periods=sma_rapido).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_n = sma_rapido  # reutiliza sma_rapido como ventana del ATR para no sumar un parámetro extra
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    rolling_max = close.rolling(lookback_max, min_periods=lookback_max).max()
    drawdown = rolling_max - close
    pullback_threshold = pullback_atr * atr

    turned_up = close > close.shift(1)

    out = pd.DataFrame(
        {
            "sma_largo": sma_largo_s,
            "sma_rapido": sma_rapido_s,
            "atr": atr,
            "rolling_max": rolling_max,
            "drawdown": drawdown,
            "pullback_threshold": pullback_threshold,
            "turned_up": turned_up.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, sma_largo, sma_rapido, lookback_max, pullback_atr, hold_max):
    close = df["close"]
    ind = indicators(df, sma_largo, sma_rapido, lookback_max, pullback_atr, hold_max)

    trend_up = close > ind["sma_largo"]
    shallow_pullback = ind["drawdown"] < ind["pullback_threshold"]
    turned_up = ind["turned_up"] > 0.5

    entries_raw = trend_up & shallow_pullback & turned_up
    entries_raw = entries_raw.fillna(False)

    exit_sma = close < ind["sma_rapido"]
    exit_sma = exit_sma.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    entries_arr = entries_raw.to_numpy()
    exit_sma_arr = exit_sma.to_numpy()
    entries_out = np.zeros(n, dtype=bool)
    exits_out = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entries_arr[i]:
                entries_out[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            if exit_sma_arr[i] or bars_in_trade >= hold_max:
                exits_out[i] = True
                in_position = False
                bars_in_trade = 0

    entries = pd.Series(entries_out, index=df.index)
    exits = pd.Series(exits_out, index=df.index)

    return entries, exits