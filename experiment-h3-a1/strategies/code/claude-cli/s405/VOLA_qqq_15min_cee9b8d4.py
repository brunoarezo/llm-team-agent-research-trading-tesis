import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vent_rango": (10, 40, "int"),
    "pct_compresion": (15, 50, "int"),
    "vent_hist": (100, 400, "int"),
    "ma_regimen": (50, 400, "int"),
    "hold_bars": (5, 30, "int"),
}


def indicators(df, vent_rango, pct_compresion, vent_hist, ma_regimen, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    rango = high.rolling(vent_rango).max() - low.rolling(vent_rango).min()

    pct_umbral = rango.rolling(vent_hist).apply(
        lambda x: np.nanpercentile(x, pct_compresion) if np.sum(~np.isnan(x)) > 1 else np.nan,
        raw=True,
    )

    comprimido = rango <= pct_umbral

    max_prev = high.rolling(vent_rango).max().shift(1)
    vol_media_prev = volume.rolling(vent_rango).mean().shift(1)

    ma_reg = close.rolling(ma_regimen).mean()

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["pct_umbral"] = pct_umbral
    out["comprimido"] = comprimido.astype(float)
    out["max_prev"] = max_prev
    out["vol_media_prev"] = vol_media_prev
    out["ma_regimen"] = ma_reg
    out["close"] = close
    out["volume"] = volume

    return out


def generate_signals(df, vent_rango, pct_compresion, vent_hist, ma_regimen, hold_bars):
    ind = indicators(df, vent_rango, pct_compresion, vent_hist, ma_regimen, hold_bars)

    close = df["close"]
    volume = df["volume"]

    comprimido_prev = ind["comprimido"].shift(1).fillna(0).astype(bool)
    max_prev = ind["max_prev"]
    vol_media_prev = ind["vol_media_prev"]
    ma_reg = ind["ma_regimen"]

    ruptura = close > max_prev
    volumen_confirma = volume > vol_media_prev
    regimen_alcista = close > ma_reg

    es_primera_barra_sesion = pd.Series(False, index=df.index)
    if isinstance(df.index, pd.DatetimeIndex):
        fecha = df.index.normalize()
        es_primera_barra_sesion = pd.Series(fecha, index=df.index).ne(
            pd.Series(fecha, index=df.index).shift(1)
        )
        es_primera_barra_sesion = es_primera_barra_sesion.fillna(True)

    entries = (
        comprimido_prev
        & ruptura
        & volumen_confirma
        & regimen_alcista
        & (~es_primera_barra_sesion)
    )
    entries = entries.fillna(False)

    nivel_ruptura = max_prev.where(entries).ffill()

    exits = pd.Series(False, index=df.index)
    n = len(df)
    entry_idx = np.flatnonzero(entries.to_numpy())
    close_vals = close.to_numpy()
    nivel_vals = nivel_ruptura.to_numpy()

    exit_idx_set = set()
    for i in entry_idx:
        limite = min(i + hold_bars, n - 1)
        salida_forzada = limite
        salida_fallo = None
        for j in range(i + 1, limite + 1):
            if close_vals[j] < nivel_vals[i]:
                salida_fallo = j
                break
        salida = salida_fallo if salida_fallo is not None else salida_forzada
        exit_idx_set.add(salida)

    if exit_idx_set:
        exits.iloc[sorted(exit_idx_set)] = True

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits