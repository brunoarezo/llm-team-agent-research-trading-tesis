import pandas as pd
import numpy as np

PARAM_SPACE = {
    "canal_n": (10, 60, "int"),
    "salida_n": (5, 40, "int"),
    "atr_n": (5, 30, "int"),
    "exp_k": (0.8, 3.0, "float"),
    "hold_max": (10, 120, "int"),
}


def indicators(df, canal_n, salida_n, atr_n, exp_k, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Extremo superior de canal_n barras anteriores, excluyendo la actual
    donchian_high = high.rolling(canal_n).max().shift(1)
    # Extremo inferior de salida_n barras anteriores, excluyendo la actual
    donchian_low_exit = low.rolling(salida_n).min().shift(1)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # ATR hasta la barra actual, y su versión "hasta la barra previa"
    atr = tr.rolling(atr_n).mean()
    atr_prev = atr.shift(1)

    expansion_ratio = tr / atr_prev

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_low_exit"] = donchian_low_exit
    out["true_range"] = tr
    out["atr"] = atr
    out["atr_prev"] = atr_prev
    out["expansion_ratio"] = expansion_ratio
    return out


def generate_signals(df, canal_n, salida_n, atr_n, exp_k, hold_max):
    ind = indicators(df, canal_n, salida_n, atr_n, exp_k, hold_max)
    close = df["close"]

    breakout_up = close > ind["donchian_high"]
    expansion_ok = ind["true_range"] > (exp_k * ind["atr_prev"])
    entries = (breakout_up & expansion_ok).fillna(False)

    breakdown = (close < ind["donchian_low_exit"]).fillna(False)

    n = len(df)
    pos = np.arange(n)
    entry_pos = np.where(entries.values, pos, np.nan)
    last_entry_pos = pd.Series(entry_pos, index=df.index).ffill()
    bars_held = pos - last_entry_pos.values
    hold_exit = pd.Series(bars_held >= hold_max, index=df.index) & last_entry_pos.notna()

    exits = (breakdown | hold_exit).fillna(False)

    return entries, exits