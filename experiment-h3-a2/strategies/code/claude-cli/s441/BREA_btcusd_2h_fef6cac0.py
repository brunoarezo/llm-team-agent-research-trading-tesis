import pandas as pd
import numpy as np

PARAM_SPACE = {
    "breakout_lookback": (20, 80, "int"),
    "confirm_bars": (1, 3, "int"),
    "exit_lookback": (8, 24, "int"),
}


def indicators(df, breakout_lookback, confirm_bars, exit_lookback):
    close = df["close"]

    # Nivel de ruptura: máximo de los cierres de las últimas breakout_lookback
    # barras cerradas, excluyendo la actual (shift(1) antes de rolling).
    level = close.shift(1).rolling(window=breakout_lookback, min_periods=breakout_lookback).max()

    # Canal opuesto (más corto) usado para la salida.
    exit_level = close.shift(1).rolling(window=exit_lookback, min_periods=exit_lookback).min()

    # Nivel de referencia "congelado" justo antes de que empezara el bloque
    # de confirm_bars barras que estamos evaluando ahora mismo.
    level_before_block = level.shift(confirm_bars - 1)

    # Cada una de las últimas confirm_bars barras cerradas debe tener su cierre
    # por encima de ese nivel congelado.
    above_level = close > level_before_block
    accepted_count = above_level.rolling(window=confirm_bars, min_periods=confirm_bars).sum()
    all_above = accepted_count >= confirm_bars

    # Momentum de aceptación: la última barra cerrada cierra por encima de la anterior.
    rising = close > close.shift(1)

    out = pd.DataFrame(index=df.index)
    out["level"] = level
    out["exit_level"] = exit_level
    out["level_before_block"] = level_before_block
    out["accepted_count"] = accepted_count
    out["all_above"] = all_above.astype(float)
    out["rising"] = rising.astype(float)
    out["close"] = close
    return out


def generate_signals(df, breakout_lookback, confirm_bars, exit_lookback):
    close = df["close"]

    level = close.shift(1).rolling(window=breakout_lookback, min_periods=breakout_lookback).max()
    exit_level = close.shift(1).rolling(window=exit_lookback, min_periods=exit_lookback).min()

    level_before_block = level.shift(confirm_bars - 1)
    above_level = close > level_before_block
    accepted_count = above_level.rolling(window=confirm_bars, min_periods=confirm_bars).sum()
    all_above = accepted_count >= confirm_bars

    rising = close > close.shift(1)

    entries = (all_above & rising).fillna(False)
    exits = (close < exit_level).fillna(False)

    entries = entries.reindex(df.index, fill_value=False)
    exits = exits.reindex(df.index, fill_value=False)

    return entries, exits