import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "donchian_n": (10, 60, "int"),
    "atr_n": (5, 30, "int"),
    "vol_pct": (0.2, 0.8, "float"),
    "exit_n": (5, 40, "int"),
}


def indicators(df, donchian_n, atr_n, vol_pct, exit_n):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    # --- Canal de ruptura para la entrada: máximo de las `donchian_n` barras
    # anteriores, excluyendo la barra actual (shift(1) antes del rolling).
    donchian_high = high.shift(1).rolling(donchian_n).max()

    # --- ATR normalizado por el precio (volatilidad relativa)
    true_range = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = true_range.rolling(atr_n).mean()
    atr_norm = atr / close

    # --- Umbral de volatilidad: percentil `vol_pct` de atr_norm sobre las
    # últimas 250 barras (solo pasado + barra actual, sin datos futuros).
    vol_threshold = atr_norm.rolling(250, min_periods=50).quantile(vol_pct)

    # --- Canal opuesto para la salida (trailing): mínimo de las `exit_n`
    # barras anteriores, excluyendo la barra actual.
    exit_low = low.shift(1).rolling(exit_n).min()

    out = pd.DataFrame(
        {
            "donchian_high": donchian_high,
            "atr": atr,
            "atr_norm": atr_norm,
            "vol_threshold": vol_threshold,
            "exit_low": exit_low,
        },
        index=df.index,
    )
    return out


def generate_signals(df, donchian_n, atr_n, vol_pct, exit_n):
    ind = indicators(df, donchian_n, atr_n, vol_pct, exit_n)
    close = df["close"]

    breakout = close > ind["donchian_high"]
    low_vol = ind["atr_norm"] < ind["vol_threshold"]

    entries = (breakout & low_vol).fillna(False)
    exits = (close < ind["exit_low"]).fillna(False)

    return entries, exits