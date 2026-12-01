import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_largo": (80, 250, "int"),
    "ma_corto": (10, 40, "int"),
    "lookback_max": (5, 25, "int"),
    "pullback_max": (0.02, 0.15, "float"),
    "exit_n": (3, 15, "int"),
}


def indicators(df, ma_largo, ma_corto, lookback_max, pullback_max, exit_n):
    close = df["close"]
    low = df["low"]

    sma_largo = close.rolling(ma_largo).mean()
    sma_corto = close.rolling(ma_corto).mean()

    # Máximo móvil de las últimas lookback_max barras, usando solo información pasada.
    rolling_max = close.rolling(lookback_max).max()
    drawdown_from_max = (rolling_max - close) / rolling_max

    prev_low = low.shift(1)

    # Máximo móvil de las últimas exit_n barras (para confirmar reanudación de tendencia).
    rolling_max_exit = close.rolling(exit_n).max()

    out = pd.DataFrame(index=df.index)
    out["sma_largo"] = sma_largo
    out["sma_corto"] = sma_corto
    out["rolling_max_lookback"] = rolling_max
    out["drawdown_from_max"] = drawdown_from_max
    out["prev_low"] = prev_low
    out["rolling_max_exit"] = rolling_max_exit
    return out


def generate_signals(df, ma_largo, ma_corto, lookback_max, pullback_max, exit_n):
    close = df["close"]
    ind = indicators(df, ma_largo, ma_corto, lookback_max, pullback_max, exit_n)

    sma_largo = ind["sma_largo"]
    sma_corto = ind["sma_corto"]
    drawdown_from_max = ind["drawdown_from_max"]
    prev_low = ind["prev_low"]
    rolling_max_exit = ind["rolling_max_exit"]

    estructura_alcista = close > sma_largo
    en_retroceso = close < sma_corto
    retroceso_somero = drawdown_from_max <= pullback_max
    presion_vendedora_cesa = close > prev_low

    entries = (
        estructura_alcista
        & en_retroceso
        & retroceso_somero
        & presion_vendedora_cesa
    ).fillna(False)

    reanudacion_confirmada = (close > sma_corto) & (close > rolling_max_exit.shift(1))
    estructura_perdida = close < sma_largo

    exits = (reanudacion_confirmada | estructura_perdida).fillna(False)

    return entries, exits