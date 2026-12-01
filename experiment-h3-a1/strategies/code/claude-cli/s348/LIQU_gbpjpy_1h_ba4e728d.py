import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ratio_mecha": (0.4, 0.8, "float"),
    "lookback": (5, 40, "int"),
    "ventana_regimen": (20, 120, "int"),
    "caida_max": (1.0, 5.0, "float"),
    "hold_max": (4, 48, "int"),
}


def indicators(df, ratio_mecha, lookback, ventana_regimen, caida_max, hold_max):
    high = df["high"]
    low = df["low"]
    open_ = df["open"]
    close = df["close"]

    rango = high - low
    mecha_inferior = pd.concat([open_, close], axis=1).min(axis=1) - low

    rango_safe = rango.replace(0.0, np.nan)
    ratio_mecha_val = mecha_inferior / rango_safe

    punto_medio = low + 0.5 * rango
    rechazo = close >= punto_medio

    min_local = low.rolling(window=lookback, min_periods=lookback).min()
    es_minimo_local = low <= min_local

    sma_regimen = close.rolling(window=ventana_regimen, min_periods=ventana_regimen).mean()

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr24 = tr.rolling(window=24, min_periods=24).mean()

    caida = (sma_regimen - close) / atr24.replace(0.0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["mecha_inferior"] = mecha_inferior
    out["ratio_mecha"] = ratio_mecha_val
    out["punto_medio"] = punto_medio
    out["rechazo"] = rechazo.astype(float)
    out["min_local"] = min_local
    out["es_minimo_local"] = es_minimo_local.astype(float)
    out["sma_regimen"] = sma_regimen
    out["atr24"] = atr24
    out["caida"] = caida
    return out


def generate_signals(df, ratio_mecha, lookback, ventana_regimen, caida_max, hold_max):
    high = df["high"]
    low = df["low"]
    open_ = df["open"]
    close = df["close"]

    rango = high - low
    mecha_inferior = pd.concat([open_, close], axis=1).min(axis=1) - low

    rango_safe = rango.replace(0.0, np.nan)
    ratio_mecha_val = mecha_inferior / rango_safe

    punto_medio = low + 0.5 * rango
    rechazo = close >= punto_medio

    cond_mecha = (ratio_mecha_val >= ratio_mecha) & rechazo & (rango > 0)

    min_local = low.rolling(window=lookback, min_periods=lookback).min()
    es_minimo_local = low <= min_local

    sma_regimen = close.rolling(window=ventana_regimen, min_periods=ventana_regimen).mean()

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr24 = tr.rolling(window=24, min_periods=24).mean()

    caida = (sma_regimen - close) / atr24.replace(0.0, np.nan)
    filtro_regimen = ~(caida > caida_max)

    senal_bruta = cond_mecha & es_minimo_local & filtro_regimen
    senal_bruta = senal_bruta.fillna(False)

    entradas = senal_bruta.shift(1).fillna(False).astype(bool)

    high_senal = high.where(senal_bruta).ffill()
    low_senal = low.where(senal_bruta).ffill()

    salida_tp = close > high_senal
    salida_sl = close < low_senal

    n = len(df)
    idx_arr = np.arange(n)
    ultima_senal_idx = pd.Series(np.where(senal_bruta.values, idx_arr, np.nan), index=df.index).ffill()
    barras_transcurridas = idx_arr - ultima_senal_idx.values
    salida_tiempo = pd.Series(barras_transcurridas >= hold_max, index=df.index)

    en_posicion_posible = ultima_senal_idx.notna()

    salidas = (salida_tp | salida_sl | salida_tiempo) & en_posicion_posible
    salidas = salidas.fillna(False).astype(bool)

    entradas = entradas.reindex(df.index).fillna(False).astype(bool)
    salidas = salidas.reindex(df.index).fillna(False).astype(bool)

    return entradas, salidas