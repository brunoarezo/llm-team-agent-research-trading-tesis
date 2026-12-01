import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "trend_ma": (40, 260, "int"),
    "pull_bars": (2, 5, "int"),
    "pull_atr": (0.5, 3.0, "float"),
    "hold_bars": (3, 20, "int"),
}


def _atr(df, n):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(n, min_periods=n).mean()


def indicators(df, trend_ma, pull_bars, pull_atr, hold_bars):
    close = df["close"]
    open_ = df["open"]

    ma = close.rolling(trend_ma, min_periods=trend_ma).mean()
    ma_ref_bars = max(1, trend_ma // 4)
    ma_rising = ma - ma.shift(ma_ref_bars)

    pull_close = close.shift(pull_bars)
    pullback_down = close < pull_close

    recent_max_close = close.rolling(ma_ref_bars, min_periods=1).max().shift(1)
    atr = _atr(df, 24)
    drawdown = recent_max_close - close
    drawdown_atr = drawdown / atr.replace(0, np.nan)

    bullish_bar = close > open_

    out = pd.DataFrame({
        "ma": ma,
        "ma_rising": ma_rising,
        "pull_close_ref": pull_close,
        "pullback_down": pullback_down.astype(float),
        "recent_max_close": recent_max_close,
        "atr24": atr,
        "drawdown": drawdown,
        "drawdown_atr": drawdown_atr,
        "bullish_bar": bullish_bar.astype(float),
    }, index=df.index)
    return out


def generate_signals(df, trend_ma, pull_bars, pull_atr, hold_bars):
    close = df["close"]
    open_ = df["open"]

    ma = close.rolling(trend_ma, min_periods=trend_ma).mean()
    ma_ref_bars = max(1, trend_ma // 4)
    ma_rising = (ma - ma.shift(ma_ref_bars)) > 0

    above_ma = close > ma

    pull_close = close.shift(pull_bars)
    pullback_down = close < pull_close

    recent_max_close = close.rolling(ma_ref_bars, min_periods=1).max().shift(1)
    atr = _atr(df, 24)
    drawdown = recent_max_close - close
    drawdown_atr = drawdown / atr.replace(0, np.nan)
    shallow_pullback = (drawdown_atr >= 0) & (drawdown_atr <= pull_atr)

    bullish_bar = close > open_

    entries = (
        above_ma
        & ma_rising
        & pullback_down
        & shallow_pullback
        & bullish_bar
    ).fillna(False)

    entries = entries & ma.notna() & atr.notna() & pull_close.notna() & recent_max_close.notna()

    n = len(df)
    exits = pd.Series(False, index=df.index)

    target_level = np.full(n, np.nan)
    stop_active = np.zeros(n, dtype=bool)
    close_vals = close.to_numpy()
    ma_vals = ma.to_numpy()
    recent_max_vals = recent_max_close.to_numpy()
    entries_vals = entries.to_numpy()

    in_pos = False
    bars_in_pos = 0
    target = np.nan

    exits_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_pos:
            bars_in_pos += 1
            cond_target = (not math.isnan(target)) and (close_vals[i] > target)
            cond_ma_break = (not math.isnan(ma_vals[i])) and (close_vals[i] < ma_vals[i])
            cond_hold = bars_in_pos >= hold_bars
            if cond_target or cond_ma_break or cond_hold:
                exits_vals[i] = True
                in_pos = False
                bars_in_pos = 0
                target = np.nan
                continue

        if (not in_pos) and entries_vals[i]:
            in_pos = True
            bars_in_pos = 0
            target = recent_max_vals[i]

    exits = pd.Series(exits_vals, index=df.index)

    return entries, exits