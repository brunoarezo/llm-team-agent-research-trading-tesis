import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "trend_bars": (20, 150, "int"),
    "look_bars": (5, 25, "int"),
    "atr_bars": (10, 35, "int"),
    "pull_atr": (0.5, 2.5, "float"),
    "tp_atr": (0.75, 3.5, "float"),
}


def indicators(df, trend_bars, look_bars, atr_bars, pull_atr, tp_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_trend = close.rolling(trend_bars).mean()
    sma_trend_shift = sma_trend.shift(trend_bars // 4)

    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_bars).mean()

    hh = high.shift(1).rolling(look_bars).max()

    pullback_atr = (hh - close) / atr

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["sma_trend_shift"] = sma_trend_shift
    out["atr"] = atr
    out["hh"] = hh
    out["pullback_atr"] = pullback_atr
    out["uptrend"] = (close > sma_trend) & (sma_trend > sma_trend_shift)
    out["recovering"] = close > prev_close
    return out


def generate_signals(df, trend_bars, look_bars, atr_bars, pull_atr, tp_atr):
    close = df["close"]
    ind = indicators(df, trend_bars, look_bars, atr_bars, pull_atr, tp_atr)

    uptrend = ind["uptrend"]
    pullback_atr = ind["pullback_atr"]
    recovering = ind["recovering"]
    sma_trend = ind["sma_trend"]
    atr = ind["atr"]

    shallow_pullback = (pullback_atr >= 0.25) & (pullback_atr <= pull_atr)

    entries_signal = uptrend & shallow_pullback & recovering
    entries_signal = entries_signal.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan

    close_vals = close.values
    sma_vals = sma_trend.values
    atr_vals = atr.values
    entry_sig_vals = entries_signal.values

    for i in range(n):
        if not in_position:
            if entry_sig_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_price = close_vals[i]
                entry_atr = atr_vals[i]
        else:
            c = close_vals[i]
            sma = sma_vals[i]
            do_exit = False

            if not np.isnan(entry_atr) and entry_atr > 0:
                tp_level = entry_price + tp_atr * entry_atr
                sl_level = entry_price - (tp_atr / 2.0) * entry_atr
                if c >= tp_level:
                    do_exit = True
                elif c <= sl_level:
                    do_exit = True

            if not do_exit and not np.isnan(sma) and c < sma:
                do_exit = True

            if do_exit:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan

    return entries, exits