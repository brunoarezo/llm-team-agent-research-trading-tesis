import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_lento": (20, 80, "int"),
    "n_pull": (2, 15, "int"),
    "hold_max": (10, 80, "int"),
}


def indicators(df, n_lento, n_pull, hold_max):
    close = df["close"]

    sma_lento = close.rolling(window=n_lento, min_periods=n_lento).mean()
    n_half = max(1, n_lento // 2)
    sma_lento_ref = sma_lento.shift(n_half)
    close_pull_ref = close.shift(n_pull)
    rolling_max_pull = close.rolling(window=n_pull, min_periods=n_pull).max()

    return pd.DataFrame(
        {
            "sma_lento": sma_lento,
            "sma_lento_ref": sma_lento_ref,
            "close_pull_ref": close_pull_ref,
            "rolling_max_pull": rolling_max_pull,
        },
        index=df.index,
    )


def generate_signals(df, n_lento, n_pull, hold_max):
    close = df["close"]
    ind = indicators(df, n_lento, n_pull, hold_max)

    sma_lento = ind["sma_lento"]
    sma_lento_ref = ind["sma_lento_ref"]
    close_pull_ref = ind["close_pull_ref"]
    rolling_max_pull = ind["rolling_max_pull"]

    tendencia_alcista = close > sma_lento
    retroceso = close < close_pull_ref
    pendiente_positiva = sma_lento > sma_lento_ref

    entry_signal = (tendencia_alcista & retroceso & pendiente_positiva).to_numpy()
    exit_price_signal = ((close > rolling_max_pull) | (close < sma_lento)).to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_position = 0

    for i in range(n):
        if in_position:
            bars_in_position += 1
            if exit_price_signal[i] or bars_in_position >= hold_max:
                exits[i] = True
                in_position = False
                bars_in_position = 0
        else:
            if entry_signal[i]:
                entries[i] = True
                in_position = True
                bars_in_position = 0

    return (
        pd.Series(entries, index=df.index),
        pd.Series(exits, index=df.index),
    )