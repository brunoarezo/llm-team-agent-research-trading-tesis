import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "sma_largo": (40, 250, "int"),
    "donchian_n": (10, 60, "int"),
    "atr_n": (5, 30, "int"),
    "retroceso_max": (0.5, 4.0, "float"),
}


def indicators(df, sma_largo, donchian_n, atr_n, retroceso_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]

    # Media larga que define el régimen de "carry sano" (tendencia de fondo positiva)
    sma = close.rolling(window=sma_largo, min_periods=sma_largo).mean()

    # Máximo reciente (canal de Donchian) y retroceso desde ese máximo
    rolling_max = high.rolling(window=donchian_n, min_periods=donchian_n).max()
    drawdown = rolling_max - close

    # ATR clásico (True Range suavizado con media móvil simple)
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    # Umbral de retroceso tolerado antes de considerar que el carry entra en fase de desplome
    drawdown_threshold = retroceso_max * atr

    # Color de la barra (1.0 alcista, 0.0 bajista/plana) como valor continuo auxiliar
    bullish_bar = (close > open_).astype(float)

    out = pd.DataFrame(
        {
            "sma": sma,
            "rolling_max": rolling_max,
            "drawdown": drawdown,
            "atr": atr,
            "drawdown_threshold": drawdown_threshold,
            "bullish_bar": bullish_bar,
        },
        index=df.index,
    )
    return out


def generate_signals(df, sma_largo, donchian_n, atr_n, retroceso_max):
    ind = indicators(df, sma_largo, donchian_n, atr_n, retroceso_max)
    close = df["close"]

    # Todo se evalúa con datos de la barra anterior ya cerrada: se desplaza 1 periodo
    close_prev = close.shift(1)
    sma_prev = ind["sma"].shift(1)
    drawdown_prev = ind["drawdown"].shift(1)
    drawdown_threshold_prev = ind["drawdown_threshold"].shift(1)
    bullish_prev = ind["bullish_bar"].shift(1)

    # Régimen de "carry sano": precio por encima de la media larga y sin desplome reciente
    regimen_sano = (close_prev > sma_prev) & (drawdown_prev < drawdown_threshold_prev)
    regimen_sano = regimen_sano.fillna(False)

    condicion_entrada = regimen_sano & (bullish_prev > 0.5)
    condicion_entrada = condicion_entrada.fillna(False)

    # Se dispara al reponerse la condición tras cada interrupción (flanco de subida)
    entries = condicion_entrada & (~condicion_entrada.shift(1).fillna(False))

    # Se sale en cuanto el carry deja de estar en régimen sano (rotura de media o desplome)
    exits = ~regimen_sano

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits