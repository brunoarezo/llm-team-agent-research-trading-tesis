import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "contract_q": (0.4, 1.2, "float"),
    "sma_trend": (20, 100, "int"),
    "breakout_n": (5, 40, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, atr_n, contract_q, sma_trend, breakout_n, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_n).mean()

    # ventana de referencia de volatilidad, derivada de atr_n (no es un
    # parámetro libre adicional: no aporta un grado de libertad nuevo)
    lookback_vol = atr_n * 3
    atr_avg = atr.shift(1).rolling(lookback_vol).mean()

    sma = close.rolling(sma_trend).mean()

    # niveles de ruptura calculados solo con barras ANTERIORES a la actual
    highest_prev = close.shift(1).rolling(breakout_n).max()
    lowest_prev = close.shift(1).rolling(breakout_n).min()

    contraction_ratio = atr / atr_avg

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_avg"] = atr_avg
    out["contraction_ratio"] = contraction_ratio
    out["sma_trend"] = sma
    out["highest_prev"] = highest_prev
    out["lowest_prev"] = lowest_prev
    out["hold_max"] = float(hold_max)
    return out


def generate_signals(df, atr_n, contract_q, sma_trend, breakout_n, hold_max):
    ind = indicators(df, atr_n, contract_q, sma_trend, breakout_n, hold_max)
    close = df["close"]

    contraction = ind["contraction_ratio"] < contract_q
    uptrend = close > ind["sma_trend"]
    breakout_up = close > ind["highest_prev"]

    entries_raw = (contraction & uptrend & breakout_up).fillna(False)

    breakdown = close < ind["lowest_prev"]
    trend_break = close < ind["sma_trend"]
    exits_raw = (breakdown | trend_break).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    entries_raw_vals = entries_raw.to_numpy()
    exits_raw_vals = exits_raw.to_numpy()
    entries_vals = np.zeros(len(df), dtype=bool)
    exits_vals = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if not in_position:
            if entries_raw_vals[i]:
                entries_vals[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            if exits_raw_vals[i] or bars_held >= hold_max:
                exits_vals[i] = True
                in_position = False
                bars_held = 0

    entries = pd.Series(entries_vals, index=df.index)
    exits = pd.Series(exits_vals, index=df.index)

    return entries, exits