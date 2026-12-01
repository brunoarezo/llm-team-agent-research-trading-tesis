import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_break": (10, 80, "int"),
    "n_trend": (20, 150, "int"),
    "n_slope": (5, 40, "int"),
    "n_exit": (5, 40, "int"),
    "atr_mult": (1.5, 6.0, "float"),
}


def indicators(df, n_break, n_trend, n_slope, n_exit, atr_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    prev_close = close.shift(1)

    donchian_high_entry = high.shift(1).rolling(window=n_break, min_periods=n_break).max()
    donchian_low_exit = low.shift(1).rolling(window=n_exit, min_periods=n_exit).min()

    sma_trend = close.rolling(window=n_trend, min_periods=n_trend).mean()
    sma_trend_prev = sma_trend.shift(n_slope)
    slope = sma_trend - sma_trend_prev

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=n_break, min_periods=n_break).mean()

    out = pd.DataFrame(index=df.index)
    out["donchian_high_entry"] = donchian_high_entry
    out["donchian_low_exit"] = donchian_low_exit
    out["sma_trend"] = sma_trend
    out["sma_trend_prev"] = sma_trend_prev
    out["slope"] = slope
    out["atr"] = atr
    return out


def generate_signals(df, n_break, n_trend, n_slope, n_exit, atr_mult):
    close = df["close"]

    ind = indicators(df, n_break, n_trend, n_slope, n_exit, atr_mult)

    breakout = close > ind["donchian_high_entry"]
    positive_slope = ind["slope"] > 0

    entries = breakout & positive_slope
    entries = entries.fillna(False)

    exit_channel = close < ind["donchian_low_exit"]
    exit_channel = exit_channel.fillna(False)

    # Stop de volatilidad: se referencia al precio de entrada y ATR
    # calculados en el momento de cada entrada, propagados hacia adelante
    # hasta la siguiente entrada (sin usar información futura).
    entry_price = close.where(entries).ffill()
    entry_atr = ind["atr"].where(entries).ffill()
    vol_stop_level = entry_price - atr_mult * entry_atr
    vol_stop_hit = (close < vol_stop_level) & vol_stop_level.notna()
    vol_stop_hit = vol_stop_hit.fillna(False)

    exits = exit_channel | vol_stop_hit

    return entries, exits