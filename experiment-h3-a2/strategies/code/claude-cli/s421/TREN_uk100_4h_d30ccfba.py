import pandas as pd
import numpy as np

PARAM_SPACE = {
    "fast_ma": (5, 40, "int"),
    "slow_ma": (45, 160, "int"),
    "atr_mult": (0.0, 1.2, "float"),
    "stop_atr": (1.0, 3.5, "float"),
}


def indicators(df, fast_ma, slow_ma, atr_mult, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    ema_fast = close.ewm(span=fast_ma, adjust=False).mean()
    ema_slow = close.ewm(span=slow_ma, adjust=False).mean()

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=14, min_periods=14).mean()

    # ATR usada en la condición de entrada: la de la barra anterior (ya cerrada)
    atr_prev = atr.shift(1)

    dist_above_slow = close - ema_slow
    long_stop_level = ema_slow - stop_atr * atr

    out = pd.DataFrame(index=df.index)
    out["ema_fast"] = ema_fast
    out["ema_slow"] = ema_slow
    out["atr"] = atr
    out["atr_prev"] = atr_prev
    out["dist_above_slow"] = dist_above_slow
    out["required_dist"] = atr_mult * atr_prev
    out["long_stop_level"] = long_stop_level
    return out


def generate_signals(df, fast_ma, slow_ma, atr_mult, stop_atr):
    ind = indicators(df, fast_ma, slow_ma, atr_mult, stop_atr)

    ema_fast = ind["ema_fast"]
    ema_slow = ind["ema_slow"]
    close = df["close"]

    trend_up = ema_fast > ema_slow
    confirmed_move = (close - ema_slow) >= ind["required_dist"]
    valid_atr = ind["atr_prev"].notna()

    entries = trend_up & confirmed_move & valid_atr
    entries = entries.fillna(False)

    trend_down = ema_fast < ema_slow
    stop_hit = close < ind["long_stop_level"]

    exits = (trend_down | stop_hit).fillna(False)

    return entries, exits