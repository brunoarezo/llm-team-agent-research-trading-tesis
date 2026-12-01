import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (40, 150, "int"),
    "ma_fast": (15, 60, "int"),
    "ma_slow": (70, 200, "int"),
}


def indicators(df, lookback, ma_fast, ma_slow):
    close = df["close"]

    ret_lb = close / close.shift(lookback) - 1
    sma_fast = close.rolling(ma_fast).mean()
    sma_slow = close.rolling(ma_slow).mean()

    out = pd.DataFrame(index=df.index)
    out["ret_lb"] = ret_lb
    out["sma_fast"] = sma_fast
    out["sma_slow"] = sma_slow
    out["trend_gap"] = sma_fast - sma_slow

    return out


def generate_signals(df, lookback, ma_fast, ma_slow):
    close = df["close"]

    ret_lb = close / close.shift(lookback) - 1
    sma_fast = close.rolling(ma_fast).mean()
    sma_slow = close.rolling(ma_slow).mean()

    long_condition = (ret_lb > 0) & (close > sma_fast) & (sma_fast > sma_slow)
    long_condition = long_condition.fillna(False)

    # Se rearma cada vez que la condición pasa de falsa a verdadera
    entries = long_condition & (~long_condition.shift(1).fillna(False))

    exit_condition = (close < sma_fast) | (ret_lb < 0)
    exits = exit_condition.fillna(False)

    return entries, exits