import pandas as pd
import numpy as np

PARAM_SPACE = {
    "don_n": (20, 150, "int"),      # ancho del rango (donchian) de varias semanas
    "clo_pos": (0.3, 0.9, "float"), # posicion minima del cierre dentro del rango de la barra
    "atr_cap": (1.0, 3.0, "float"), # tope de ATR actual vs su mediana pasada
    "exit_n": (5, 40, "int"),       # canal de salida (mas corto que don_n)
    "hold_max": (5, 60, "int"),     # barras maximas en posicion
}


def indicators(df, don_n, clo_pos, atr_cap, exit_n, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Niveles calculados solo con barras PREVIAS (excluyen la barra actual).
    prior_high = high.shift(1)
    prior_low = low.shift(1)

    donchian_high = prior_high.rolling(don_n, min_periods=don_n).max()
    exit_low = prior_low.rolling(exit_n, min_periods=exit_n).min()

    # Posicion del cierre dentro del rango de la barra actual (0 = low, 1 = high).
    bar_range = (high - low).replace(0.0, np.nan)
    close_position = (close - low) / bar_range

    # ATR(14) clasico, usando el cierre previo para el true range.
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14, min_periods=14).mean()

    # Mediana del ATR sobre las don_n barras PREVIAS (no incluye la barra actual).
    atr_median = atr.shift(1).rolling(don_n, min_periods=don_n).median()
    atr_threshold = atr_median * atr_cap

    out = pd.DataFrame(
        {
            "donchian_high": donchian_high,
            "exit_low": exit_low,
            "close_position": close_position,
            "atr": atr,
            "atr_median": atr_median,
            "atr_threshold": atr_threshold,
        },
        index=df.index,
    )
    return out


def generate_signals(df, don_n, clo_pos, atr_cap, exit_n, hold_max):
    ind = indicators(df, don_n, clo_pos, atr_cap, exit_n, hold_max)
    close = df["close"]

    breakout = close > ind["donchian_high"]
    strong_close = ind["close_position"] > clo_pos
    vol_ok = ind["atr"] <= ind["atr_threshold"]

    entry_signal = (breakout & strong_close & vol_ok).fillna(False).to_numpy()
    exit_channel = (close < ind["exit_low"]).fillna(False).to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            if exit_channel[i] or bars_held >= hold_max:
                exits[i] = True
                in_position = False
                bars_held = 0
        else:
            if entry_signal[i]:
                entries[i] = True
                in_position = True
                bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits