import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_larga": (80, 250, "int"),
    "ma_corta": (5, 30, "int"),
    "ma_estructura_lag": (10, 60, "int"),
    "hold_max": (3, 20, "int"),
}

def indicators(df, ma_larga, ma_corta, ma_estructura_lag, hold_max):
    close = df["close"]

    sma_larga = close.rolling(ma_larga).mean()
    sma_corta = close.rolling(ma_corta).mean()
    sma_larga_lag = sma_larga.shift(ma_estructura_lag)

    estructura_alcista = (sma_larga > sma_larga_lag) & (close > sma_larga)
    cruce_bajista = (close < sma_corta) & (close.shift(1) >= sma_corta.shift(1))
    resuelto = close > sma_corta

    out = pd.DataFrame(index=df.index)
    out["sma_larga"] = sma_larga
    out["sma_corta"] = sma_corta
    out["sma_larga_lag"] = sma_larga_lag
    out["estructura_alcista"] = estructura_alcista.astype(float)
    out["cruce_bajista"] = cruce_bajista.astype(float)
    out["resuelto"] = resuelto.astype(float)
    return out


def generate_signals(df, ma_larga, ma_corta, ma_estructura_lag, hold_max):
    close = df["close"]

    sma_larga = close.rolling(ma_larga).mean()
    sma_corta = close.rolling(ma_corta).mean()
    sma_larga_lag = sma_larga.shift(ma_estructura_lag)

    estructura_alcista = (sma_larga > sma_larga_lag) & (close > sma_larga)
    cruce_bajista = (close < sma_corta) & (close.shift(1) >= sma_corta.shift(1))

    entries_signal = estructura_alcista & cruce_bajista
    entries = entries_signal.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0

    close_vals = close.values
    sma_corta_vals = sma_corta.values
    sma_larga_vals = sma_larga.values
    entries_vals = entries.values

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            c = close_vals[i]
            sc = sma_corta_vals[i]
            sl = sma_larga_vals[i]

            resuelto = (not np.isnan(sc)) and (c > sc)
            estructura_rota = (not np.isnan(sl)) and (c < sl)
            tiempo_agotado = bars_in_pos >= hold_max

            if resuelto or estructura_rota or tiempo_agotado:
                exits.iloc[i] = True
                in_position = False
                bars_in_pos = 0
        else:
            if entries_vals[i]:
                in_position = True
                bars_in_pos = 0

    return entries, exits