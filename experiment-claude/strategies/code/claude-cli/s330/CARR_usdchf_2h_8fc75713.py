import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_estructura": (20, 80, "int"),
    "n_pendiente": (5, 25, "int"),
    "n_corto": (5, 20, "int"),
    "n_atr": (7, 30, "int"),
    "k_entrada": (0.5, 2.5, "float"),
}


def indicators(df, n_estructura, n_pendiente, n_corto, n_atr, k_entrada):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_estructura = close.rolling(n_estructura).mean()
    sma_estructura_prev = sma_estructura.shift(n_pendiente)
    pendiente_positiva = sma_estructura > sma_estructura_prev

    sma_corto = close.rolling(n_corto).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(n_atr).mean()

    retroceso_norm = (close - sma_corto) / atr

    estructura_ok = (close > sma_estructura) & pendiente_positiva

    out = pd.DataFrame(index=df.index)
    out["sma_estructura"] = sma_estructura
    out["sma_estructura_prev"] = sma_estructura_prev
    out["pendiente_positiva"] = pendiente_positiva.astype(float)
    out["sma_corto"] = sma_corto
    out["atr"] = atr
    out["retroceso_norm"] = retroceso_norm
    out["estructura_ok"] = estructura_ok.astype(float)
    out["umbral_entrada"] = -k_entrada
    return out


def generate_signals(df, n_estructura, n_pendiente, n_corto, n_atr, k_entrada):
    ind = indicators(df, n_estructura, n_pendiente, n_corto, n_atr, k_entrada)

    # Usar solo información de la barra cerrada anterior.
    estructura_ok_prev = ind["estructura_ok"].shift(1).fillna(0).astype(bool)
    retroceso_prev = ind["retroceso_norm"].shift(1)

    entries = estructura_ok_prev & (retroceso_prev < -k_entrada)
    entries = entries.fillna(False)

    retroceso_cerrado = retroceso_prev >= 0
    retroceso_cerrado = retroceso_cerrado.fillna(False)

    exits = retroceso_cerrado & (~entries)
    exits = exits.fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits