import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_banda": (10, 60, "int"),
    "k_banda": (1.0, 3.5, "float"),
    "n_largo": (100, 300, "int"),
    "umbral_vol": (1.0, 3.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, n_banda, k_banda, n_largo, umbral_vol, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Banda de reversión: media y desviación de corto/medio plazo
    sma_banda = close.rolling(window=n_banda, min_periods=n_banda).mean()
    std_banda = close.rolling(window=n_banda, min_periods=n_banda).std()
    banda_inferior = sma_banda - k_banda * std_banda

    # Filtro de tendencia larga
    sma_largo = close.rolling(window=n_largo, min_periods=n_largo).mean()

    # ATR (periodo fijo de 14, sub-componente auxiliar del filtro de volatilidad)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    n_atr = 14
    atr = tr.rolling(window=n_atr, min_periods=n_atr).mean()
    # Mediana histórica del ATR sobre la misma ventana larga que la tendencia
    atr_mediana = atr.rolling(window=n_largo, min_periods=n_largo).median()

    return pd.DataFrame(
        {
            "sma_banda": sma_banda,
            "std_banda": std_banda,
            "banda_inferior": banda_inferior,
            "sma_largo": sma_largo,
            "atr": atr,
            "atr_mediana": atr_mediana,
        },
        index=df.index,
    )


def generate_signals(df, n_banda, k_banda, n_largo, umbral_vol, hold_max):
    ind = indicators(df, n_banda, k_banda, n_largo, umbral_vol, hold_max)
    close = df["close"]

    cond_banda = close < ind["banda_inferior"]
    cond_tendencia = close > ind["sma_largo"]
    cond_vol = ind["atr"] <= (umbral_vol * ind["atr_mediana"])

    raw_entries = (cond_banda & cond_tendencia & cond_vol).fillna(False).to_numpy()
    price_exit = (close >= ind["sma_banda"]).fillna(False).to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0

    # Simulación secuencial: solo usa información hasta la barra i (sin lookahead)
    for i in range(n):
        if not in_position:
            if raw_entries[i]:
                entries[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            if price_exit[i] or bars_in_trade >= hold_max:
                exits[i] = True
                in_position = False
                bars_in_trade = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits