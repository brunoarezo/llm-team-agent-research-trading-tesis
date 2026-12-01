import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "brk_frac": (0.0, 0.5, "float"),
    "tick_mult": (0.8, 2.5, "float"),
    "vol_n": (10, 60, "int"),
    "min_rango_atr": (0.3, 1.2, "float"),
    "hold_barras": (1, 3, "int"),
}


def _first_bar_mask(df):
    fechas = df.index.normalize()
    return pd.Series(fechas, index=df.index).ne(pd.Series(fechas, index=df.index).shift(1)).fillna(True)


def indicators(df, brk_frac, tick_mult, vol_n, min_rango_atr, hold_barras):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    es_primera = _first_bar_mask(df)

    rango_primera = (high - low).where(es_primera)
    rango_primera = rango_primera.ffill()

    max_primera = high.where(es_primera).ffill()
    min_primera = low.where(es_primera).ffill()

    # ATR(20) clásico, usando solo datos pasados
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr20 = tr.rolling(window=20, min_periods=20).mean()

    vol_media = volume.rolling(window=vol_n, min_periods=vol_n).mean().shift(1)

    umbral_ruptura = max_primera + brk_frac * rango_primera
    exceso_breakout = close - umbral_ruptura
    ratio_volumen = volume / vol_media
    ratio_rango_atr = rango_primera / atr20

    out = pd.DataFrame({
        "es_primera_barra": es_primera,
        "max_primera": max_primera,
        "min_primera": min_primera,
        "rango_primera": rango_primera,
        "umbral_ruptura": umbral_ruptura,
        "exceso_breakout": exceso_breakout,
        "atr20": atr20,
        "vol_media": vol_media,
        "ratio_volumen": ratio_volumen,
        "ratio_rango_atr": ratio_rango_atr,
    }, index=df.index)
    return out


def generate_signals(df, brk_frac, tick_mult, vol_n, min_rango_atr, hold_barras):
    ind = indicators(df, brk_frac, tick_mult, vol_n, min_rango_atr, hold_barras)

    es_primera = ind["es_primera_barra"]
    es_segunda = es_primera.shift(1).fillna(False) & (~es_primera)

    cond_breakout = ind["exceso_breakout"] > 0
    cond_volumen = ind["ratio_volumen"] > tick_mult
    cond_rango = ind["ratio_rango_atr"] > min_rango_atr

    entrada_valida = es_segunda & cond_breakout & cond_volumen & cond_rango
    entrada_valida = entrada_valida.fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    idx_entradas = np.flatnonzero(entrada_valida.to_numpy())
    for i in idx_entradas:
        entries[i] = True
        j = i + hold_barras
        if j < n:
            exits[j] = True
        else:
            exits[n - 1] = True

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits