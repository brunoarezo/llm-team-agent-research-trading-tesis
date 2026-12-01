import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_rapido": (5, 30, "int"),
    "sma_largo": (50, 220, "int"),
    "hold_bars": (5, 60, "int"),
}


def indicators(df, sma_rapido, sma_largo, hold_bars):
    close = df["close"]

    sma_fast = close.rolling(sma_rapido).mean()
    sma_slow = close.rolling(sma_largo).mean()

    estructura_alcista = close > sma_slow
    close_prev = close.shift(1)
    sma_fast_prev = sma_fast.shift(1)

    debajo_prev = close_prev < sma_fast_prev
    encima_actual = close > sma_fast

    out = pd.DataFrame(index=df.index)
    out["sma_fast"] = sma_fast
    out["sma_slow"] = sma_slow
    out["estructura_alcista"] = estructura_alcista.astype(float)
    out["debajo_prev"] = debajo_prev.astype(float)
    out["encima_actual"] = encima_actual.astype(float)
    return out


def generate_signals(df, sma_rapido, sma_largo, hold_bars):
    close = df["close"]

    sma_fast = close.rolling(sma_rapido).mean()
    sma_slow = close.rolling(sma_largo).mean()

    estructura_alcista = close > sma_slow
    close_prev = close.shift(1)
    sma_fast_prev = sma_fast.shift(1)

    debajo_prev = close_prev < sma_fast_prev
    encima_actual = close > sma_fast

    entries = estructura_alcista & debajo_prev & encima_actual
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    estructura_np = estructura_alcista.to_numpy()

    for i in entry_idx:
        limite_tiempo = min(i + hold_bars, n - 1)
        salida_marcada = False
        for j in range(i + 1, limite_tiempo + 1):
            if not estructura_np[j]:
                exits.iloc[j] = True
                salida_marcada = True
                break
        if not salida_marcada and limite_tiempo > i:
            exits.iloc[limite_tiempo] = True

    return entries, exits