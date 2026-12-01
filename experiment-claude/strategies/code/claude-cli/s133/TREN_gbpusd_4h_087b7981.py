import pandas as pd
import numpy as np

PARAM_SPACE = {
    "don_n": (40, 80, "int"),
    "atr_n": (7, 21, "int"),
    "exit_n": (10, 40, "int"),
    "hold_max": (30, 150, "int"),
}


def indicators(df, don_n, atr_n, exit_n, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    # Máximo/mínimo de cierres, evaluados sobre barras previas (excluida la actual)
    donchian_high = close.shift(1).rolling(window=don_n, min_periods=don_n).max()
    donchian_low_exit = close.shift(1).rolling(window=exit_n, min_periods=exit_n).min()

    # True Range y ATR (Wilder simplificado con media móvil simple)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    # Media del ATR sobre una ventana más larga (régimen de volatilidad)
    atr_avg_window = atr_n * 4
    atr_avg = atr.rolling(window=atr_avg_window, min_periods=atr_avg_window).mean()

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_low_exit"] = donchian_low_exit
    out["atr"] = atr
    out["atr_avg"] = atr_avg
    out["vol_expansion"] = atr - atr_avg
    return out


def generate_signals(df, don_n, atr_n, exit_n, hold_max):
    close = df["close"]
    ind = indicators(df, don_n, atr_n, exit_n, hold_max)

    breakout = close > ind["donchian_high"]
    vol_rising = ind["atr"] > ind["atr_avg"]

    valid = ind["donchian_high"].notna() & ind["atr_avg"].notna()
    entries_raw = (breakout & vol_rising & valid).fillna(False)

    exit_breakdown_raw = (close < ind["donchian_low_exit"]) & ind["donchian_low_exit"].notna()
    exit_breakdown_raw = exit_breakdown_raw.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    entries_vals = entries_raw.values
    exit_breakdown_vals = exit_breakdown_raw.values

    for i in range(n):
        if not in_position:
            if entries_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            if exit_breakdown_vals[i] or bars_in_trade >= hold_max:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0

    return entries, exits