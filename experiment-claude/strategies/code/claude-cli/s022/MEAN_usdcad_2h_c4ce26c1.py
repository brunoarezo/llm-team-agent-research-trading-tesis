import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_rango": (5, 30, "int"),
    "f_rango": (0.0, 1.0, "float"),
    "n_atr": (5, 30, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, n_rango, f_rango, n_atr, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rolling_low = low.rolling(n_rango).min()
    rolling_high = high.rolling(n_rango).max()
    rango = rolling_high - rolling_low

    umbral_entrada = rolling_low + f_rango * rango

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(n_atr).mean()
    atr_mediana = atr.rolling(n_rango).median()

    sma_salida = close.rolling(n_rango).mean()

    out = pd.DataFrame(index=df.index)
    out["rolling_low"] = rolling_low
    out["rolling_high"] = rolling_high
    out["rango"] = rango
    out["umbral_entrada"] = umbral_entrada
    out["atr"] = atr
    out["atr_mediana"] = atr_mediana
    out["sma_salida"] = sma_salida
    return out


def generate_signals(df, n_rango, f_rango, n_atr, hold_max):
    ind = indicators(df, n_rango, f_rango, n_atr, hold_max)
    close = df["close"]

    cond_precio = close < ind["umbral_entrada"]
    cond_volatilidad = ind["atr"] > ind["atr_mediana"]

    entries_raw = (cond_precio & cond_volatilidad).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    close_vals = close.values
    sma_vals = ind["sma_salida"].values
    entry_signal_vals = entries_raw.values

    for i in range(n):
        if not in_position:
            if entry_signal_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            sma_i = sma_vals[i]
            reverted = (not np.isnan(sma_i)) and (close_vals[i] > sma_i)
            timed_out = bars_in_trade >= hold_max
            if reverted or timed_out:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0

    return entries, exits