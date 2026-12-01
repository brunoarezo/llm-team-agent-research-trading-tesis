import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback_high": (10, 60, "int"),
    "trend_ma": (50, 250, "int"),
    "hold_bars": (4, 30, "int"),
}


def indicators(df, lookback_high, trend_ma, hold_bars):
    close = df["close"]

    rolling_high = close.shift(1).rolling(window=lookback_high, min_periods=lookback_high).max()
    half_lb = max(2, lookback_high // 2)
    rolling_low_half = close.shift(1).rolling(window=half_lb, min_periods=half_lb).min()
    trend_sma = close.rolling(window=trend_ma, min_periods=trend_ma).mean()

    out = pd.DataFrame(index=df.index)
    out["close"] = close
    out["rolling_high"] = rolling_high
    out["rolling_low_half"] = rolling_low_half
    out["trend_sma"] = trend_sma
    out["dist_to_high"] = close - rolling_high
    out["dist_to_trend"] = close - trend_sma
    out["dist_to_low_half"] = close - rolling_low_half

    return out


def generate_signals(df, lookback_high, trend_ma, hold_bars):
    ind = indicators(df, lookback_high, trend_ma, hold_bars)
    close = ind["close"]

    breakout_cond = close > ind["rolling_high"]
    trend_cond = close > ind["trend_sma"]
    failed_breakout_cond = close < ind["rolling_low_half"]

    raw_entry_signal = (breakout_cond & trend_cond).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    position_open = False
    entry_idx = -1

    for i in range(n):
        if position_open:
            bars_held = i - entry_idx
            failed = bool(failed_breakout_cond.iloc[i]) if not pd.isna(failed_breakout_cond.iloc[i]) else False
            time_exit = bars_held >= hold_bars

            if failed or time_exit:
                exits.iloc[i] = True
                position_open = False
                entry_idx = -1
        else:
            if raw_entry_signal.iloc[i]:
                entries.iloc[i] = True
                position_open = True
                entry_idx = i

    return entries, exits