import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_tendencia": (10, 60, "int"),
    "atr_n": (5, 30, "int"),
    "atr_ref_n": (50, 200, "int"),
    "mult_vol": (1.0, 3.0, "float"),
    "hold_bars": (10, 30, "int"),
}


def _hora_cierre_mask(index):
    # última barra antes de las 16:30 UTC -> hora local de la barra == 15
    return index.hour == 15


def _hora_apertura_mask(index):
    # primera barra tras la reapertura de contado alemana (aprox. 07:00 UTC)
    return index.hour == 7


def indicators(df, n_tendencia, atr_n, atr_ref_n, mult_vol, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_tendencia = close.rolling(n_tendencia, min_periods=n_tendencia).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    atr_mediana_larga = atr.rolling(atr_ref_n, min_periods=atr_ref_n).median()

    ratio_vol = atr / atr_mediana_larga

    out = pd.DataFrame(index=df.index)
    out["sma_tendencia"] = sma_tendencia
    out["atr"] = atr
    out["atr_mediana_larga"] = atr_mediana_larga
    out["ratio_vol"] = ratio_vol
    out["es_barra_cierre"] = _hora_cierre_mask(df.index)
    out["es_barra_apertura"] = _hora_apertura_mask(df.index)
    return out


def generate_signals(df, n_tendencia, atr_n, atr_ref_n, mult_vol, hold_bars):
    ind = indicators(df, n_tendencia, atr_n, atr_ref_n, mult_vol, hold_bars)
    close = df["close"]

    tendencia_alcista = close > ind["sma_tendencia"]
    vol_normal = ind["ratio_vol"] <= mult_vol

    condiciones_ok = tendencia_alcista & vol_normal & ind["sma_tendencia"].notna() & ind["ratio_vol"].notna()

    entries = ind["es_barra_cierre"] & condiciones_ok

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    apertura_arr = ind["es_barra_apertura"].to_numpy()

    for i in entry_idx:
        limite = min(i + hold_bars, n - 1)
        salida_fijada = False
        for j in range(i + 1, limite + 1):
            if apertura_arr[j]:
                exits.iloc[j] = True
                salida_fijada = True
                break
        if not salida_fijada:
            exits.iloc[limite] = True

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits