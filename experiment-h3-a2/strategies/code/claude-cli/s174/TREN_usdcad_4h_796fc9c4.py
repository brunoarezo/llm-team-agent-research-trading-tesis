import pandas as pd
import numpy as np

PARAM_SPACE = {
    "don_n": (10, 60, "int"),
    "exit_n": (5, 40, "int"),
    "width_lookback": (50, 200, "int"),
    "stop_atr": (1.0, 5.0, "float"),
    "atr_n": (7, 28, "int"),
}


def indicators(df, don_n, exit_n, width_lookback, stop_atr, atr_n):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Canal de Donchian de entrada (excluye la barra actual)
    donchian_high = high.rolling(don_n).max().shift(1)
    donchian_low = low.rolling(don_n).min().shift(1)

    # Canal de Donchian de salida (más corto, excluye la barra actual)
    exit_low = low.rolling(exit_n).min().shift(1)

    # Anchura del canal de entrada, normalizada por el precio
    channel_width = (donchian_high - donchian_low) / close
    width_median = channel_width.rolling(width_lookback).median()

    # ATR(atr_n) clásico, usando solo información pasada
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_low"] = donchian_low
    out["exit_low"] = exit_low
    out["channel_width"] = channel_width
    out["width_median"] = width_median
    out["atr"] = atr
    return out


def generate_signals(df, don_n, exit_n, width_lookback, stop_atr, atr_n):
    ind = indicators(df, don_n, exit_n, width_lookback, stop_atr, atr_n)
    close = df["close"]

    breakout = close > ind["donchian_high"]
    expanding = ind["channel_width"] > ind["width_median"]

    entries = (breakout & expanding).fillna(False)

    exit_channel = close < ind["exit_low"]

    # Stop basado en ATR desde el precio de entrada: se reconstruye barra a
    # barra usando solo el precio de entrada de la posición abierta más
    # reciente (información ya conocida en el momento de cada barra).
    entry_price = pd.Series(np.nan, index=df.index)
    atr_at_entry = pd.Series(np.nan, index=df.index)
    in_position = False
    current_entry_price = np.nan
    current_atr = np.nan
    exits_list = np.zeros(len(df), dtype=bool)

    close_vals = close.values
    entries_vals = entries.values
    exit_channel_vals = exit_channel.values
    atr_vals = ind["atr"].values

    for i in range(len(df)):
        if in_position:
            stop_level = current_entry_price - stop_atr * current_atr
            hit_stop = (
                not np.isnan(stop_level) and close_vals[i] < stop_level
            )
            if exit_channel_vals[i] or hit_stop:
                exits_list[i] = True
                in_position = False
                current_entry_price = np.nan
                current_atr = np.nan
        else:
            if entries_vals[i]:
                in_position = True
                current_entry_price = close_vals[i]
                current_atr = atr_vals[i]

    exits = pd.Series(exits_list, index=df.index)

    return entries, exits