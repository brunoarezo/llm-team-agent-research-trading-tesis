import pandas as pd
import numpy as np

PARAM_SPACE = {
    "look_n": (15, 50, "int"),
    "drop_atr": (1.0, 2.8, "float"),
    "atr_n": (10, 35, "int"),
    "trend_n": (50, 150, "int"),
    "hold_look": (5, 20, "int"),
}


def _atr(df, atr_n):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(atr_n, min_periods=atr_n).mean()


def indicators(df, look_n, drop_atr, atr_n, trend_n, hold_look):
    atr = _atr(df, atr_n)

    # Máximo de las look_n barras previas (sin incluir la actual)
    prior_high = df["high"].shift(1).rolling(look_n, min_periods=look_n).max()

    # Caída desde ese máximo hasta el mínimo de la barra actual
    drop = prior_high - df["low"]
    drop_in_atr = drop / atr

    midpoint = (df["high"] + df["low"]) / 2.0
    close_above_mid = df["close"] - midpoint

    trend_ma = df["close"].rolling(trend_n, min_periods=trend_n).mean()
    dist_to_trend_pct = (df["close"] - trend_ma) / trend_ma

    hold_high = df["high"].shift(1).rolling(hold_look, min_periods=hold_look).max()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["prior_high"] = prior_high
    out["drop_in_atr"] = drop_in_atr
    out["close_above_mid"] = close_above_mid
    out["trend_ma"] = trend_ma
    out["dist_to_trend_pct"] = dist_to_trend_pct
    out["hold_high"] = hold_high
    return out


def generate_signals(df, look_n, drop_atr, atr_n, trend_n, hold_look):
    ind = indicators(df, look_n, drop_atr, atr_n, trend_n, hold_look)

    dislocation = ind["drop_in_atr"] >= drop_atr
    absorbed = ind["close_above_mid"] > 0
    discount = ind["dist_to_trend_pct"] <= 0.01

    entries = dislocation & absorbed & discount
    entries = entries.fillna(False)

    exits = df["close"] > ind["hold_high"]
    exits = exits.fillna(False)

    valid = ind[["atr", "prior_high", "trend_ma", "hold_high"]].notna().all(axis=1)
    entries = entries & valid

    return entries, exits