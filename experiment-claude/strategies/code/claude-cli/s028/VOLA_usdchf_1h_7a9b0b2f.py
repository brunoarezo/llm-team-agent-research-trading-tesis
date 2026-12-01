import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_corto": (4, 24, "int"),
    "n_largo": (24, 120, "int"),
    "umbral_contraccion": (0.3, 0.8, "float"),
    "umbral_salida": (0.8, 1.5, "float"),
    "hold_bars": (6, 72, "int"),
}


def indicators(df, n_corto, n_largo, umbral_contraccion, umbral_salida, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr_corto = tr.rolling(window=n_corto, min_periods=n_corto).mean()
    atr_largo = tr.rolling(window=n_largo, min_periods=n_largo).mean()
    sma_corto = close.rolling(window=n_corto, min_periods=n_corto).mean()
    ratio = atr_corto / atr_largo

    out = pd.DataFrame(
        {
            "tr": tr,
            "atr_corto": atr_corto,
            "atr_largo": atr_largo,
            "ratio": ratio,
            "sma_corto": sma_corto,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_corto, n_largo, umbral_contraccion, umbral_salida, hold_bars):
    ind = indicators(df, n_corto, n_largo, umbral_contraccion, umbral_salida, hold_bars)
    ratio = ind["ratio"]
    sma_corto = ind["sma_corto"]
    close = df["close"]

    contraccion = ratio < umbral_contraccion
    bajo_sma = close < sma_corto
    raw_entry = (contraccion & bajo_sma).fillna(False)

    n = len(df)
    ratio_vals = ratio.to_numpy()
    sma_vals = sma_corto.to_numpy()
    close_vals = close.to_numpy()
    raw_entry_vals = raw_entry.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    en_posicion = False
    barras_en_posicion = 0

    for i in range(n):
        if not en_posicion:
            if raw_entry_vals[i]:
                entries_arr[i] = True
                en_posicion = True
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            reexpansion = (not np.isnan(ratio_vals[i])) and ratio_vals[i] > umbral_salida
            sobre_sma = (not np.isnan(sma_vals[i])) and close_vals[i] > sma_vals[i]
            timeout = barras_en_posicion >= hold_bars
            if reexpansion or sobre_sma or timeout:
                exits_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits