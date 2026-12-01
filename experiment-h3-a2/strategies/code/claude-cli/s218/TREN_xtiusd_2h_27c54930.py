import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_lookback": (5, 40, "int"),
    "n_filtro": (10, 100, "int"),
    "hold_bars": (8, 48, "int"),
}


def indicators(df, n_lookback, n_filtro, hold_bars):
    close = df["close"]

    roc = close / close.shift(n_lookback) - 1.0
    sma_filtro = close.rolling(n_filtro).mean()

    out = pd.DataFrame(index=df.index)
    out["roc"] = roc
    out["sma_filtro"] = sma_filtro
    out["above_sma"] = (close > sma_filtro).astype(float)
    return out


def generate_signals(df, n_lookback, n_filtro, hold_bars):
    close = df["close"]

    roc = close / close.shift(n_lookback) - 1.0
    sma_filtro = close.rolling(n_filtro).mean()

    roc_prev = roc.shift(1)

    cross_up = (roc_prev <= 0) & (roc > 0)
    above_filter = close > sma_filtro
    cross_down = (roc_prev > 0) & (roc <= 0)

    valid = roc.notna() & roc_prev.notna() & sma_filtro.notna()

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    idx = df.index
    for i in range(len(idx)):
        if not valid.iloc[i]:
            if in_position:
                bars_in_trade += 1
            continue

        if in_position:
            bars_in_trade += 1
            exit_signal = (bars_in_trade >= hold_bars) or bool(cross_down.iloc[i])
            if exit_signal:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0
        else:
            if bool(cross_up.iloc[i]) and bool(above_filter.iloc[i]):
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0

    return entries, exits