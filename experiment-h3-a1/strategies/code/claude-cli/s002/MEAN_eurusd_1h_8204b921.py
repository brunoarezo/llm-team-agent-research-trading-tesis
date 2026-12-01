import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "atr_period": (10, 30, "int"),
    "k_atr": (0.5, 3.0, "float"),
    "sma_trend_period": (20, 80, "int"),
    "exit_sma_period": (5, 20, "int"),
    "max_bars": (5, 40, "int"),
}


def indicators(df, atr_period, k_atr, sma_trend_period, exit_sma_period, max_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    close_prev = close.shift(1)

    # True Range y ATR (causal, sin centrar)
    tr1 = high - low
    tr2 = (high - close_prev).abs()
    tr3 = (low - close_prev).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = true_range.rolling(window=atr_period, min_periods=atr_period).mean()

    # Umbral de caída anómala respecto al cierre de la barra anterior
    drop_threshold = close_prev - k_atr * atr

    # Filtro de tendencia: SMA larga
    sma_trend = close.rolling(window=sma_trend_period, min_periods=sma_trend_period).mean()

    # SMA de salida (reversión completada)
    sma_exit = close.rolling(window=exit_sma_period, min_periods=exit_sma_period).mean()

    # Confirmación de volumen: media de 20 barras (volumen de tics)
    vol_ma20 = volume.rolling(window=20, min_periods=20).mean()
    volume_ratio = volume / vol_ma20

    out = pd.DataFrame(index=df.index)
    out["true_range"] = true_range
    out["atr"] = atr
    out["close_prev"] = close_prev
    out["drop_threshold"] = drop_threshold
    out["sma_trend"] = sma_trend
    out["sma_exit"] = sma_exit
    out["vol_ma20"] = vol_ma20
    out["volume_ratio"] = volume_ratio
    out["max_bars"] = max_bars

    return out


def generate_signals(df, atr_period, k_atr, sma_trend_period, exit_sma_period, max_bars):
    ind = indicators(df, atr_period, k_atr, sma_trend_period, exit_sma_period, max_bars)
    close = df["close"]

    VOLUME_MULT = 1.5  # umbral fijo de confirmación de volumen (1.5x media 20 barras)

    valid = (
        ind["atr"].notna()
        & ind["drop_threshold"].notna()
        & ind["sma_trend"].notna()
        & ind["vol_ma20"].notna()
    )

    entries = (
        valid
        & (close < ind["drop_threshold"])
        & (close < ind["sma_trend"])
        & (ind["volume_ratio"] > VOLUME_MULT)
    )
    entries = entries.fillna(False)

    # Salida por reversión: el cierre supera la SMA corta
    exit_reversion = (close > ind["sma_exit"]).fillna(False)

    # Salida por tiempo: N barras desde la última entrada (causal, sin mirar futuro)
    entry_groups = entries.cumsum()
    bars_since_entry = df.groupby(entry_groups).cumcount()
    exit_time = bars_since_entry >= max_bars

    exits = exit_reversion | exit_time

    return entries, exits