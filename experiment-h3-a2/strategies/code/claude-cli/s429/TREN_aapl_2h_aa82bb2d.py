import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_long": (80, 450, "int"),
    "ma_short": (8, 60, "int"),
    "hold_bars": (4, 30, "int"),
    "atr_mult": (0.5, 3.0, "float"),
}


def indicators(df, ma_long, ma_short, hold_bars, atr_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_long = close.rolling(ma_long).mean()
    sma_short = close.rolling(ma_short).mean()

    sma_long_prev20 = sma_long.shift(20)
    sma_long_rising = sma_long > sma_long_prev20

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()

    reentry_target = sma_short + atr_mult * atr

    out = pd.DataFrame(index=df.index)
    out["sma_long"] = sma_long
    out["sma_short"] = sma_short
    out["sma_long_rising"] = sma_long_rising
    out["atr"] = atr
    out["reentry_target"] = reentry_target
    out["close"] = close
    out["open"] = df["open"]

    return out


def generate_signals(df, ma_long, ma_short, hold_bars, atr_mult):
    ind = indicators(df, ma_long, ma_short, hold_bars, atr_mult)

    close = df["close"]
    open_ = df["open"]

    above_long = close > ind["sma_long"]
    below_short = close < ind["sma_short"]
    rising_long = ind["sma_long_rising"]
    bullish_bar = close > open_

    entry_cond = above_long & below_short & rising_long & bullish_bar
    entry_cond = entry_cond.fillna(False)

    exit_target = close > ind["reentry_target"]
    exit_breakdown = close < ind["sma_long"]
    exit_cond_base = (exit_target | exit_breakdown).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    entry_vals = entry_cond.values
    exit_vals = exit_cond_base.values

    for i in range(n):
        if not in_position:
            if entry_vals[i]:
                entries.iat[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            if exit_vals[i] or bars_in_trade >= hold_bars:
                exits.iat[i] = True
                in_position = False
                bars_in_trade = 0

    return entries, exits