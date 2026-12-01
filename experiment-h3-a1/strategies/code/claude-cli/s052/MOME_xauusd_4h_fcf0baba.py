import pandas as pd
import numpy as np

PARAM_SPACE = {
    "formation_period": (30, 90, "int"),
    "accel_period": (7, 25, "int"),
    "accel_ratio": (0.15, 0.6, "float"),
    "breakout_period": (5, 20, "int"),
    "exit_ma_period": (15, 50, "int"),
}


def indicators(df, formation_period, accel_period, accel_ratio, breakout_period, exit_ma_period):
    close = df["close"]
    high = df["high"]

    ret_formation = close.pct_change(formation_period)
    ret_accel = close.pct_change(accel_period)
    accel_threshold = ret_formation * accel_ratio

    # Máximo de las N barras PREVIAS (excluye la barra actual: shift(1))
    prior_high_max = high.rolling(breakout_period).max().shift(1)

    exit_ma = close.rolling(exit_ma_period).mean()

    out = pd.DataFrame(index=df.index)
    out["ret_formation"] = ret_formation
    out["ret_accel"] = ret_accel
    out["accel_threshold"] = accel_threshold
    out["prior_high_max"] = prior_high_max
    out["exit_ma"] = exit_ma
    return out


def generate_signals(df, formation_period, accel_period, accel_ratio, breakout_period, exit_ma_period):
    ind = indicators(
        df,
        formation_period=formation_period,
        accel_period=accel_period,
        accel_ratio=accel_ratio,
        breakout_period=breakout_period,
        exit_ma_period=exit_ma_period,
    )

    close = df["close"]

    trend_up = ind["ret_formation"] > 0
    accelerating = ind["ret_accel"] > ind["accel_threshold"]
    breakout = close > ind["prior_high_max"]

    entries = (trend_up & accelerating & breakout).fillna(False)

    below_ma = close < ind["exit_ma"]
    decel_negative = ind["ret_accel"] < 0
    exits = (below_ma | decel_negative).fillna(False)

    return entries, exits