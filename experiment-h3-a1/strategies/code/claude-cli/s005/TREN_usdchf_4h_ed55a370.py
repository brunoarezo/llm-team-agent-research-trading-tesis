import pandas as pd
import numpy as np

PARAM_SPACE = {
    "range_period": (120, 400, "int"),
    "range_pct": (65.0, 92.0, "float"),
    "trend_ma": (60, 200, "int"),
    "pullback_k": (5, 20, "int"),
    "pullback_ma": (10, 35, "int"),
    "exit_ma": (30, 100, "int"),
}


def indicators(df, range_period, range_pct, trend_ma, pullback_k, pullback_ma, exit_ma):
    close = df["close"]

    roll_high = close.rolling(range_period, min_periods=range_period).max()
    roll_low = close.rolling(range_period, min_periods=range_period).min()
    range_threshold = roll_low + (roll_high - roll_low) * (range_pct / 100.0)

    trend_sma = close.rolling(trend_ma, min_periods=trend_ma).mean()
    exit_sma = close.rolling(exit_ma, min_periods=exit_ma).mean()
    pullback_sma = close.rolling(pullback_ma, min_periods=pullback_ma).mean()

    donchian_high_k = close.rolling(pullback_k, min_periods=pullback_k).max()
    struct_low_20 = close.rolling(20, min_periods=20).min()

    bull_regime = (close > range_threshold) & (close > trend_sma)

    below_pullback_ma = close < pullback_sma
    # true si TODAS las K barras previas (excluyendo la actual) estuvieron por
    # debajo de la media de retroceso -> retroceso somero confirmado
    was_below_prior_k = (
        below_pullback_ma.shift(1)
        .rolling(pullback_k, min_periods=pullback_k)
        .sum()
        == pullback_k
    )

    prior_donchian_high_k = donchian_high_k.shift(1)

    out = pd.DataFrame(index=df.index)
    out["roll_high"] = roll_high
    out["roll_low"] = roll_low
    out["range_threshold"] = range_threshold
    out["trend_sma"] = trend_sma
    out["exit_sma"] = exit_sma
    out["pullback_sma"] = pullback_sma
    out["donchian_high_k"] = donchian_high_k
    out["prior_donchian_high_k"] = prior_donchian_high_k
    out["struct_low_20"] = struct_low_20
    out["bull_regime"] = bull_regime.astype(float)
    out["was_below_prior_k"] = was_below_prior_k.astype(float)
    return out


def generate_signals(df, range_period, range_pct, trend_ma, pullback_k, pullback_ma, exit_ma):
    ind = indicators(
        df,
        range_period=range_period,
        range_pct=range_pct,
        trend_ma=trend_ma,
        pullback_k=pullback_k,
        pullback_ma=pullback_ma,
        exit_ma=exit_ma,
    )
    close = df["close"]

    bull_regime = ind["bull_regime"] > 0.5
    was_below_prior_k = ind["was_below_prior_k"] > 0.5

    # cruce alcista del máximo de las K barras previas (sin mirar la barra actual)
    crossed_up = (close > ind["prior_donchian_high_k"]) & (
        close.shift(1) <= ind["prior_donchian_high_k"].shift(1)
    )

    entries = bull_regime & was_below_prior_k & crossed_up
    entries = entries.fillna(False)

    end_of_regime = close < ind["exit_sma"]
    structural_stop = close < ind["struct_low_20"]

    exits = (end_of_regime | structural_stop).fillna(False)

    return entries, exits