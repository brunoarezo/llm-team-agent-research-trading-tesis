import pandas as pd
import numpy as np

PARAM_SPACE = {
    "N": (3, 15, "int"),            # ventana corta de volumen de tics (sequía / rango de ruptura)
    "W": (24, 150, "int"),          # ventana larga de referencia de volumen de tics
    "q": (0.2, 0.8, "float"),       # umbral de ratio (sequía de actividad)
    "H": (8, 32, "int"),            # barras máximas de permanencia (salida por tiempo)
    "exit_lookback": (2, 6, "int"), # barras para el mínimo de salida por reversión
}


def indicators(df, N, W, q, H, exit_lookback):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    # Volumen de tics medio en ventana corta (N) y larga (W)
    vol_short = volume.rolling(N, min_periods=N).mean()
    vol_long = volume.rolling(W, min_periods=W).mean()
    vol_ratio = vol_short / vol_long

    # Máximo de las N barras de "sequía" previas a la barra actual (sin mirar el futuro)
    range_high_prev = high.rolling(N, min_periods=N).max().shift(1)

    # Mínimo de las últimas `exit_lookback` barras previas a la actual, para la salida
    min_low_exit = low.rolling(exit_lookback, min_periods=exit_lookback).min().shift(1)

    out = pd.DataFrame(index=df.index)
    out["vol_short"] = vol_short
    out["vol_long"] = vol_long
    out["vol_ratio"] = vol_ratio
    out["range_high_prev"] = range_high_prev
    out["min_low_exit"] = min_low_exit
    return out


def generate_signals(df, N, W, q, H, exit_lookback):
    close = df["close"]
    volume = df["volume"]

    ind = indicators(df, N, W, q, H, exit_lookback)

    # --- Entrada ---
    # Sequía de actividad: el ratio de la barra ANTERIOR (últimas N barras) cae por
    # debajo de q. Usamos shift(1) para que la condición se evalúe solo con
    # información disponible hasta el cierre de la barra previa.
    dryness_prev = ind["vol_ratio"].shift(1)
    dry_condition = dryness_prev < q

    # Ruptura: el cierre de la barra actual supera el máximo de las N barras
    # de sequía inmediatamente anteriores.
    breakout_condition = close > ind["range_high_prev"]

    entries = (dry_condition & breakout_condition).fillna(False)

    # --- Salida ---
    # 1) El volumen de tics de la barra actual vuelve a superar la media de W
    #    barras (reaparición de actividad/liquidez) y el precio cierra por
    #    debajo del mínimo de las últimas `exit_lookback` barras previas.
    vol_return_condition = (volume > ind["vol_long"]).fillna(False)
    price_break_condition = (close < ind["min_low_exit"]).fillna(False)
    reversal_exit = vol_return_condition & price_break_condition

    # 2) Salida por tiempo: H barras desde la entrada.
    bar_idx = pd.Series(np.arange(len(df)), index=df.index)
    trade_id = entries.cumsum()
    entry_bar_idx = bar_idx.groupby(trade_id).transform("first")
    bars_since_entry = bar_idx - entry_bar_idx
    time_exit = (bars_since_entry >= H) & (trade_id > 0)

    exits = (reversal_exit | time_exit).fillna(False)

    return entries, exits