import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (20, 100, "int"),
    "vol_mult": (1.0, 3.0, "float"),
    "salida_n": (10, 60, "int"),
    "hold_max": (20, 150, "int"),
    "sma_lookback": (10, 40, "int"),
}


def indicators(df, donchian_n, vol_mult, salida_n, hold_max, sma_lookback):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    # Máximo de N cierres anteriores, excluyendo la barra actual (ruptura)
    donchian_high = close.rolling(donchian_n).max().shift(1)

    # Media de volumen de tics de las 20 barras previas (excluye la actual)
    vol_avg20 = volume.rolling(20).mean().shift(1)
    vol_ratio = volume / vol_avg20.replace(0, np.nan)

    # Posición del cierre dentro del rango de su propia barra
    rango = (high - low).replace(0, np.nan)
    close_position = (close - low) / rango

    # Filtro de régimen: pendiente de la SMA100
    sma100 = close.rolling(100).mean()
    sma100_ref = sma100.shift(sma_lookback)

    # Mínimo de N cierres anteriores para el trailing de salida
    exit_low = close.rolling(salida_n).min().shift(1)

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["vol_avg20"] = vol_avg20
    out["vol_ratio"] = vol_ratio
    out["close_position"] = close_position
    out["sma100"] = sma100
    out["sma100_ref"] = sma100_ref
    out["exit_low"] = exit_low
    return out


def generate_signals(df, donchian_n, vol_mult, salida_n, hold_max, sma_lookback):
    ind = indicators(df, donchian_n, vol_mult, salida_n, hold_max, sma_lookback)
    close = df["close"]

    entry_cond = (
        (close > ind["donchian_high"])
        & (ind["vol_ratio"] > vol_mult)
        & (ind["close_position"] > 0.66)
        & (ind["sma100"] > ind["sma100_ref"])
    ).fillna(False)

    exit_trailing = (close < ind["exit_low"]).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    pos_open = False
    bars_held = 0

    entry_arr = entry_cond.to_numpy()
    exit_arr = exit_trailing.to_numpy()
    n = len(df)

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if pos_open:
            bars_held += 1
            if exit_arr[i] or bars_held >= hold_max:
                exits_arr[i] = True
                pos_open = False
                bars_held = 0
        else:
            if entry_arr[i]:
                entries_arr[i] = True
                pos_open = True
                bars_held = 0

    entries[:] = entries_arr
    exits[:] = exits_arr

    return entries, exits