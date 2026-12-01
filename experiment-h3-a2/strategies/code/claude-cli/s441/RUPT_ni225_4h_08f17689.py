import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_lookback": (15, 100, "int"),
    "exit_lookback": (4, 25, "int"),
}


def indicators(df, entry_lookback, exit_lookback):
    close = df["close"]

    # Canal de entrada: máximo y mínimo de los cierres de las entry_lookback
    # barras anteriores (excluida la actual) -> todo con shift(1) para no
    # usar la barra en curso.
    prev_close = close.shift(1)
    hhc_entry = prev_close.rolling(entry_lookback).max()
    llc_entry = prev_close.rolling(entry_lookback).min()

    # Amplitud relativa del canal de entrada en el momento de evaluar la
    # ruptura (usa solo información hasta t-1).
    channel_width = (hhc_entry - llc_entry) / close.shift(1)
    # Mediana móvil de esa amplitud sobre las últimas 500 barras (histórico,
    # sin mirar al futuro).
    width_median = channel_width.rolling(500, min_periods=50).median()

    # Canal de salida: mínimo de los cierres de las exit_lookback barras
    # anteriores (excluida la actual).
    llc_exit = prev_close.rolling(exit_lookback).min()

    out = pd.DataFrame(index=df.index)
    out["hhc_entry"] = hhc_entry
    out["llc_entry"] = llc_entry
    out["channel_width"] = channel_width
    out["width_median"] = width_median
    out["llc_exit"] = llc_exit
    return out


def generate_signals(df, entry_lookback, exit_lookback):
    close = df["close"]
    ind = indicators(df, entry_lookback, exit_lookback)

    breakout = close > ind["hhc_entry"]
    compressed = ind["channel_width"] < ind["width_median"]

    entries = (breakout & compressed).fillna(False)

    exits = (close < ind["llc_exit"]).fillna(False)

    return entries, exits