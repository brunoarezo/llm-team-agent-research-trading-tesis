import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_er": (8, 20, "int"),
    "k_umbral_er": (0.9, 1.4, "float"),
    "n_salida": (6, 16, "int"),
}


def indicators(df, n_er, k_umbral_er, n_salida):
    close = df["close"]

    # Efficiency Ratio de Kaufman
    net_change = (close - close.shift(n_er)).abs()
    diffs = close.diff().abs()
    volatility_sum = diffs.rolling(window=n_er).sum()
    er = net_change / volatility_sum.replace(0.0, np.nan)

    threshold = k_umbral_er / math.sqrt(n_er)

    sma_salida = close.rolling(window=n_salida).mean()

    # ATR(14) para el stop duro
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr14 = tr.rolling(window=14).mean()

    out = pd.DataFrame(index=df.index)
    out["close_shift_n_er"] = close.shift(n_er)
    out["er"] = er
    out["threshold"] = pd.Series(threshold, index=df.index)
    out["sma_salida"] = sma_salida
    out["atr14"] = atr14
    return out


def generate_signals(df, n_er, k_umbral_er, n_salida):
    close = df["close"]
    ind = indicators(df, n_er, k_umbral_er, n_salida)

    cond_close_mayor = close > ind["close_shift_n_er"]
    cond_er = ind["er"] > ind["threshold"]
    cond_sobre_sma = close > ind["sma_salida"]

    entries = (cond_close_mayor & cond_er & cond_sobre_sma).fillna(False)

    # No operar en la barra de las 00:00 del broker
    hours = pd.Series(df.index.hour, index=df.index)
    entries = entries & (hours != 0)

    exits_sma = (close < ind["sma_salida"]).fillna(False)

    # Stop duro: necesita rastrear el precio de entrada en curso
    atr14 = ind["atr14"]
    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = np.nan

    entries_arr = entries.to_numpy()
    exits_sma_arr = exits_sma.to_numpy()
    close_arr = close.to_numpy()
    atr_arr = atr14.to_numpy()

    for i in range(n):
        if in_position:
            stop_level = entry_price - 2.5 * atr_arr[i] if not np.isnan(atr_arr[i]) else np.nan
            hit_stop = (not np.isnan(stop_level)) and (close_arr[i] < stop_level)
            if exits_sma_arr[i] or hit_stop:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
        else:
            if entries_arr[i]:
                in_position = True
                entry_price = close_arr[i]

    return entries, exits