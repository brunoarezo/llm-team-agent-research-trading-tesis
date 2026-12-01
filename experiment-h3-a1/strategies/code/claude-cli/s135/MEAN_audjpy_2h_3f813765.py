import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_down": (2, 6, "int"),
    "k_atr": (0.5, 3.0, "float"),
    "atr_n": (7, 30, "int"),
    "trend_n": (10, 60, "int"),
    "max_hold": (2, 15, "int"),
}


def indicators(df, n_down, k_atr, atr_n, trend_n, max_hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # ATR (Wilder-style, usando solo datos pasados)
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    # Secuencia de cierres consecutivamente decrecientes
    is_down = close < prev_close
    down_streak = is_down.astype(int).groupby(
        (~is_down).cumsum()
    ).cumsum()

    # Caída acumulada del tramo bajista actual (positiva = magnitud de la caída)
    close_n_down_ago = close.shift(n_down)
    drop_size = close_n_down_ago - close

    # Media móvil de tendencia
    trend_ma = close.rolling(trend_n, min_periods=trend_n).mean()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["down_streak"] = down_streak
    out["drop_size"] = drop_size
    out["drop_in_atr"] = drop_size / atr
    out["trend_ma"] = trend_ma
    out["close_above_trend"] = close - trend_ma
    return out


def generate_signals(df, n_down, k_atr, atr_n, trend_n, max_hold):
    close = df["close"]
    prev_close = close.shift(1)

    ind = indicators(df, n_down, k_atr, atr_n, trend_n, max_hold)

    valid = ind["atr"].notna() & ind["trend_ma"].notna() & ind["drop_size"].notna()

    entry_condition = (
        (ind["down_streak"] >= n_down)
        & (ind["drop_in_atr"] >= k_atr)
        & (close > ind["trend_ma"])
        & valid
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0
    entry_idx = -1

    close_vals = close.values
    entry_cond_vals = entry_condition.values

    for i in range(n):
        if not in_position:
            if entry_cond_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0
                entry_idx = i
        else:
            bars_in_trade += 1
            bullish_close = i > 0 and close_vals[i] > close_vals[i - 1]
            hold_expired = bars_in_trade >= max_hold
            if bullish_close or hold_expired:
                exits.iloc[i] = True
                in_position = False

    return entries, exits