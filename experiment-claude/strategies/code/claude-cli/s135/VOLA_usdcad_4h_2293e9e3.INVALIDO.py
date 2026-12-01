import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_corto": (3, 15, "int"),
    "n_largo": (20, 80, "int"),
    "ratio_contraccion": (0.3, 0.9, "float"),
    "ma_filtro": (20, 100, "int"),
    "k_expansion": (1.2, 3.0, "float"),
}

# Tiempo máximo de permanencia en la operación, en barras de 4h.
# No es un parámetro libre porque no cambia la lógica de contracción/expansión,
# solo actúa como salvaguarda de tiempo.
HOLD_MAX_BARS = 40


def indicators(df, n_corto, n_largo, ratio_contraccion, ma_filtro, k_expansion):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)  # solo pasado, no lookahead

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr_corto = tr.rolling(n_corto, min_periods=n_corto).mean()
    atr_largo = tr.rolling(n_largo, min_periods=n_largo).mean()
    ratio = atr_corto / atr_largo

    ma_filtro_series = close.rolling(ma_filtro, min_periods=ma_filtro).mean()
    midpoint = (high + low) / 2.0

    out = pd.DataFrame(
        {
            "tr": tr,
            "atr_corto": atr_corto,
            "atr_largo": atr_largo,
            "ratio": ratio,
            "ma_filtro": ma_filtro_series,
            "midpoint": midpoint,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_corto, n_largo, ratio_contraccion, ma_filtro, k_expansion):
    ind = indicators(df, n_corto, n_largo, ratio_contraccion, ma_filtro, k_expansion)

    ratio = ind["ratio"].to_numpy()
    ma_filtro_arr = ind["ma_filtro"].to_numpy()
    midpoint = ind["midpoint"].to_numpy()
    atr_largo = ind["atr_largo"].to_numpy()
    tr = ind["tr"].to_numpy()
    close = df["close"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_atr_largo = np.nan
    bars_in_trade = 0

    for i in range(n):
        if not in_position:
            r = ratio[i]
            m = ma_filtro_arr[i]
            mp = midpoint[i]
            if np.isnan(r) or np.isnan(m) or np.isnan(mp):
                continue

            cond_contraccion = r < ratio_contraccion          # rango extremadamente comprimido
            cond_estructura = close[i] > m                    # estructura no bajista
            cond_parte_baja = close[i] < mp                   # entra en la parte baja del rango

            if cond_contraccion and cond_estructura and cond_parte_baja:
                entries[i] = True
                in_position = True
                entry_atr_largo = atr_largo[i]
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            a = entry_atr_largo
            cur_tr = tr[i]

            cond_expansion = (not np.isnan(cur_tr)) and (not np.isnan(a)) and (cur_tr > k_expansion * a)
            cond_tiempo = bars_in_trade >= HOLD_MAX_BARS

            if cond_expansion or cond_tiempo:
                exits[i] = True
                in_position = False
                entry_atr_largo = np.nan
                bars_in_trade = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits