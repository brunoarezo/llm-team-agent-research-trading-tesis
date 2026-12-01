import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_largo": (150, 750, "int"),
    "n_corto": (5, 40, "int"),
    "m": (5, 40, "int"),
    "q": (0.05, 0.35, "float"),
    "max_hold": (10, 120, "int"),
}


def indicators(df, n_largo, n_corto, m, q, max_hold):
    close = df["close"]

    sma_largo = close.rolling(n_largo, min_periods=n_largo).mean()
    sma_corto = close.rolling(n_corto, min_periods=n_corto).mean()
    umbral_retroceso = close.rolling(m, min_periods=m).quantile(q)

    return pd.DataFrame(
        {
            "sma_largo": sma_largo,
            "sma_corto": sma_corto,
            "umbral_retroceso": umbral_retroceso,
        },
        index=df.index,
    )


def generate_signals(df, n_largo, n_corto, m, q, max_hold):
    ind = indicators(df, n_largo, n_corto, m, q, max_hold)

    close = df["close"].to_numpy()
    sma_largo = ind["sma_largo"].to_numpy()
    sma_corto = ind["sma_corto"].to_numpy()
    umbral = ind["umbral_retroceso"].to_numpy()

    n = len(df)

    regimen_alcista = close > sma_largo
    senal_retroceso = close <= umbral
    raw_entry = (
        regimen_alcista
        & senal_retroceso
        & ~np.isnan(sma_largo)
        & ~np.isnan(umbral)
    )

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            recuperado = (not np.isnan(sma_corto[i])) and (close[i] > sma_corto[i])
            tiempo_agotado = bars_held >= max_hold
            if recuperado or tiempo_agotado:
                exits[i] = True
                in_position = False
                bars_held = 0
        else:
            if raw_entry[i]:
                entries[i] = True
                in_position = True
                bars_held = 0

    return (
        pd.Series(entries, index=df.index),
        pd.Series(exits, index=df.index),
    )