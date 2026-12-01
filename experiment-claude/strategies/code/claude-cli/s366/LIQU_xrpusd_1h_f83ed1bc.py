import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_atr": (5, 30, "int"),
    "k_rango": (1.2, 3.0, "float"),
    "cuartil_max": (0.1, 0.4, "float"),
    "umbral_tp": (0.5, 3.0, "float"),
    "hold_max": (3, 48, "int"),
}


def indicators(df, ventana_atr, k_rango, cuartil_max, umbral_tp, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    rango = high - low

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=ventana_atr, min_periods=ventana_atr).mean()

    media_rango = rango.rolling(window=ventana_atr, min_periods=ventana_atr).mean()

    rango_extremo = rango > (k_rango * media_rango)

    denom = (high - low).replace(0, np.nan)
    posicion_cierre = (close - low) / denom

    cierre_bajo = posicion_cierre < cuartil_max
    retorno_negativo = close < open_

    condicion_entrada = rango_extremo & cierre_bajo & retorno_negativo

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["media_rango"] = media_rango
    out["atr"] = atr
    out["posicion_cierre"] = posicion_cierre
    out["condicion_entrada"] = condicion_entrada.astype(bool)

    return out


def generate_signals(df, ventana_atr, k_rango, cuartil_max, umbral_tp, hold_max):
    ind = indicators(df, ventana_atr, k_rango, cuartil_max, umbral_tp, hold_max)

    n = len(df)
    close = df["close"]
    atr = ind["atr"]

    condicion = ind["condicion_entrada"].to_numpy()

    entries = np.zeros(n, dtype=bool)
    # La condición se evalúa en la barra t (ya cerrada) y la entrada ocurre
    # en la apertura de t+1, es decir, la señal de entrada se marca en el
    # índice siguiente a la barra que cumple la condición.
    entries[1:] = condicion[:-1]

    exits = np.zeros(n, dtype=bool)

    close_vals = close.to_numpy()
    atr_vals = atr.to_numpy()

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    take_profit_level = np.nan

    for i in range(n):
        if in_position:
            barras_transcurridas = i - entry_idx
            tp_alcanzado = (
                not np.isnan(take_profit_level) and close_vals[i] > take_profit_level
            )
            tiempo_agotado = barras_transcurridas >= hold_max

            if tp_alcanzado or tiempo_agotado:
                exits[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                take_profit_level = np.nan

        if entries[i] and not in_position:
            in_position = True
            entry_idx = i
            entry_price = close_vals[i]
            atr_en_entrada = atr_vals[i]
            if np.isnan(atr_en_entrada):
                take_profit_level = np.inf
            else:
                take_profit_level = entry_price + umbral_tp * atr_en_entrada

    entries_series = pd.Series(entries, index=df.index).fillna(False).astype(bool)
    exits_series = pd.Series(exits, index=df.index).fillna(False).astype(bool)

    return entries_series, exits_series