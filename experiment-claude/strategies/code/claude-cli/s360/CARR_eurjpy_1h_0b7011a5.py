import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_lenta": (30, 120, "int"),
    "ma_rapida": (5, 25, "int"),
    "pend_bars": (10, 60, "int"),
    "hold_max": (10, 80, "int"),
}


def indicators(df, ma_lenta, ma_rapida, pend_bars, hold_max):
    close = df["close"]
    low = df["low"]

    sma_lenta = close.rolling(ma_lenta).mean()
    sma_rapida = close.rolling(ma_rapida).mean()

    sma_lenta_prev = sma_lenta.shift(pend_bars)
    estructura_alcista = sma_lenta > sma_lenta_prev

    retroceso_contenido = (close < sma_rapida) & (close > sma_lenta)

    min_ma_rapida_prev = low.shift(1).rolling(ma_rapida).min()
    sin_cascada_stops = low >= min_ma_rapida_prev

    out = pd.DataFrame(index=df.index)
    out["sma_lenta"] = sma_lenta
    out["sma_rapida"] = sma_rapida
    out["sma_lenta_prev"] = sma_lenta_prev
    out["estructura_alcista"] = estructura_alcista.astype(float)
    out["retroceso_contenido"] = retroceso_contenido.astype(float)
    out["min_ma_rapida_prev"] = min_ma_rapida_prev
    out["sin_cascada_stops"] = sin_cascada_stops.astype(float)

    return out


def generate_signals(df, ma_lenta, ma_rapida, pend_bars, hold_max):
    close = df["close"]
    low = df["low"]

    sma_lenta = close.rolling(ma_lenta).mean()
    sma_rapida = close.rolling(ma_rapida).mean()

    sma_lenta_prev = sma_lenta.shift(pend_bars)
    estructura_alcista = sma_lenta > sma_lenta_prev

    retroceso_contenido = (close < sma_rapida) & (close > sma_lenta)

    min_ma_rapida_prev = low.shift(1).rolling(ma_rapida).min()
    sin_cascada_stops = low >= min_ma_rapida_prev

    entries = (estructura_alcista & retroceso_contenido & sin_cascada_stops).fillna(False)

    recupera_rapida = close > sma_rapida
    rompe_lenta = close < sma_lenta

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    recupera_arr = recupera_rapida.to_numpy()
    rompe_arr = rompe_lenta.to_numpy()

    for i in entry_idx:
        limite = min(i + hold_max, n - 1)
        salida_hecha = False
        for j in range(i + 1, limite + 1):
            if recupera_arr[j] or rompe_arr[j]:
                exits.iloc[j] = True
                salida_hecha = True
                break
        if not salida_hecha and limite < n:
            exits.iloc[limite] = True

    return entries, exits