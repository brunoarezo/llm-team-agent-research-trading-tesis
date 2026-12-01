import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_larga": (20, 250, "int"),
    "rsi_periodo": (5, 25, "int"),
    "rsi_umbral": (20.0, 60.0, "float"),
    "hold_max": (3, 60, "int"),
}


def _rsi(close, periodo):
    delta = close.diff()
    ganancia = delta.clip(lower=0.0)
    perdida = (-delta).clip(lower=0.0)
    # Suavizado de Wilder (EWM con alpha=1/periodo), solo con datos pasados
    avg_gan = ganancia.ewm(alpha=1.0 / periodo, min_periods=periodo, adjust=False).mean()
    avg_per = perdida.ewm(alpha=1.0 / periodo, min_periods=periodo, adjust=False).mean()
    rs = avg_gan / avg_per.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.where(avg_per != 0.0, 100.0)
    return rsi


def indicators(df, ma_larga, rsi_periodo, rsi_umbral, hold_max):
    close = df["close"]
    open_ = df["open"]

    sma_larga = close.rolling(window=ma_larga, min_periods=ma_larga).mean()
    rsi = _rsi(close, rsi_periodo)
    bar_alcista = close - open_

    out = pd.DataFrame(index=df.index)
    out["sma_larga"] = sma_larga
    out["rsi"] = rsi
    out["bar_alcista"] = bar_alcista
    out["rsi_umbral"] = rsi_umbral
    out["rsi_umbral_salida"] = 100.0 - rsi_umbral
    out["hold_max"] = hold_max
    return out


def generate_signals(df, ma_larga, rsi_periodo, rsi_umbral, hold_max):
    ind = indicators(df, ma_larga, rsi_periodo, rsi_umbral, hold_max)
    close = df["close"]
    open_ = df["open"]

    sma_larga = ind["sma_larga"]
    rsi = ind["rsi"]

    tendencia_alcista = close > sma_larga
    retroceso = rsi < rsi_umbral
    vela_alcista = close > open_

    entradas = (tendencia_alcista & retroceso & vela_alcista).fillna(False)

    rsi_recuperado = rsi > (100.0 - rsi_umbral)
    rompe_tendencia = close < sma_larga
    salida_rsi_o_trend = (rsi_recuperado | rompe_tendencia).fillna(False)

    # Barras transcurridas desde la última entrada (solo con información pasada)
    n = len(df)
    idx_pos = np.arange(n)
    entry_positions = np.where(entradas.values, idx_pos, np.nan)
    entry_positions = pd.Series(entry_positions, index=df.index).ffill()
    bars_since_entry = idx_pos - entry_positions.values
    salida_hold = pd.Series(bars_since_entry >= hold_max, index=df.index)
    salida_hold = salida_hold & entry_positions.notna()
    salida_hold = salida_hold.fillna(False)

    salidas = (salida_rsi_o_trend | salida_hold).fillna(False)

    entradas = entradas.astype(bool)
    salidas = salidas.astype(bool)

    return entradas, salidas