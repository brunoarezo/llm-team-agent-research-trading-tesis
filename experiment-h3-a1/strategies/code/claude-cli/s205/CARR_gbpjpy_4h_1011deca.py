import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (20, 100, "int"),
    "look_n": (10, 50, "int"),
    "atr_k": (0.5, 4.0, "float"),
}


def indicators(df, ma_n, look_n, atr_k):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Media móvil de tendencia base (causal)
    sma = close.rolling(ma_n, min_periods=ma_n).mean()

    # True Range y ATR causales, ventana look_n
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(look_n, min_periods=look_n).mean()

    # Mínimo de la ventana reciente y de la ventana previa (sin solaparse)
    recent_min = low.rolling(look_n, min_periods=look_n).min()
    prior_min = recent_min.shift(look_n)

    # Umbral de estructura ordenada para la entrada (basado en la ventana previa)
    entry_floor = prior_min - atr_k * atr

    # Umbral de liquidación de carry para la salida (basado en la ventana actual)
    exit_floor = recent_min - atr_k * atr

    out = pd.DataFrame(
        {
            "sma": sma,
            "atr": atr,
            "recent_min": recent_min,
            "prior_min": prior_min,
            "entry_floor": entry_floor,
            "exit_floor": exit_floor,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ma_n, look_n, atr_k):
    ind = indicators(df, ma_n, look_n, atr_k)
    close = df["close"]

    above_ma = close > ind["sma"]
    structure_ok = ind["recent_min"] >= ind["entry_floor"]

    entries = (above_ma & structure_ok).fillna(False)

    liquidation = close < ind["exit_floor"]
    below_ma = close < ind["sma"]

    exits = (liquidation | below_ma).fillna(False)

    return entries, exits