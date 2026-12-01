import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_period": (10, 40, "int"),
    "exit_period": (5, 30, "int"),
    "trend_period": (100, 300, "int"),
}


def indicators(df, entry_period, exit_period, trend_period):
    # Máximo y mínimo de canal calculados solo con barras PASADAS
    # (shift(1) excluye la barra actual del propio cálculo del canal).
    rolling_high = df["close"].shift(1).rolling(entry_period).max()
    rolling_low = df["close"].shift(1).rolling(exit_period).min()

    # Media móvil de tendencia de largo plazo.
    trend_ma = df["close"].rolling(trend_period).mean()

    out = pd.DataFrame(index=df.index)
    out["rolling_high"] = rolling_high
    out["rolling_low"] = rolling_low
    out["trend_ma"] = trend_ma
    out["dist_to_high"] = df["close"] - rolling_high
    out["dist_to_low"] = df["close"] - rolling_low
    out["dist_to_trend"] = df["close"] - trend_ma
    return out


def generate_signals(df, entry_period, exit_period, trend_period):
    ind = indicators(df, entry_period, exit_period, trend_period)

    entries = (df["close"] > ind["rolling_high"]) & (df["close"] > ind["trend_ma"])
    exits = (df["close"] < ind["rolling_low"]) | (df["close"] < ind["trend_ma"])

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits