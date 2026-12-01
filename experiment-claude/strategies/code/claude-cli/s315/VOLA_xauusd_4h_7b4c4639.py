import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (7, 28, "int"),
    "lookback": (40, 200, "int"),
    "pctl": (0.10, 0.40, "float"),
    "persist": (3, 15, "int"),
    "sma_filtro": (30, 150, "int"),
}


def _atr(df, atr_n):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    return atr


def indicators(df, atr_n, lookback, pctl, persist, sma_filtro):
    close = df["close"]

    atr = _atr(df, atr_n)

    # Percentil móvil (solo pasado) del ATR sobre 'lookback' barras
    atr_pctl_level = atr.rolling(lookback, min_periods=lookback).quantile(pctl)
    atr_median_level = atr.rolling(lookback, min_periods=lookback).median()

    is_contracted = atr < atr_pctl_level
    contracted_count = is_contracted.rolling(persist, min_periods=persist).sum()
    contraction_persistente = contracted_count >= persist

    sma = close.rolling(sma_filtro, min_periods=sma_filtro).mean()
    encima_sma = close > sma

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_pctl_level"] = atr_pctl_level
    out["atr_median_level"] = atr_median_level
    out["is_contracted"] = is_contracted.astype(float)
    out["contraction_persistente"] = contraction_persistente.astype(float)
    out["sma"] = sma
    out["encima_sma"] = encima_sma.astype(float)

    return out


def generate_signals(df, atr_n, lookback, pctl, persist, sma_filtro):
    ind = indicators(df, atr_n, lookback, pctl, persist, sma_filtro)

    close = df["close"]

    entries = (ind["contraction_persistente"] > 0) & (ind["encima_sma"] > 0)
    entries = entries.fillna(False)

    atr = ind["atr"]
    atr_median_level = ind["atr_median_level"]
    sma = ind["sma"]

    salida_expansion = atr > atr_median_level
    salida_sma = close < sma

    exits = salida_expansion | salida_sma
    exits = exits.fillna(False)

    hold_max = lookback  # límite temporal ligado a la ventana de referencia, sin nuevo parámetro
    # Salida forzada por tiempo máximo en posición, calculada barra a barra sin usar info futura
    entry_idx = pd.Series(np.where(entries.values, np.arange(len(df)), np.nan), index=df.index)
    entry_idx_ffill = entry_idx.ffill()
    bars_since_entry = pd.Series(np.arange(len(df)), index=df.index) - entry_idx_ffill
    salida_tiempo = bars_since_entry >= hold_max
    salida_tiempo = salida_tiempo.fillna(False)

    exits = exits | salida_tiempo

    return entries, exits