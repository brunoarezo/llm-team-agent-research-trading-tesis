import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_window": (50, 300, "int"),
    "channel_window": (10, 60, "int"),
    "pullback_pct": (0.2, 0.8, "float"),
    "hold_max": (10, 80, "int"),
}


def indicators(df, trend_window, channel_window, pullback_pct, hold_max):
    close = df["close"]

    trend_ma = close.rolling(trend_window, min_periods=trend_window).mean()

    channel_high = df["high"].rolling(channel_window, min_periods=channel_window).max()
    channel_low = df["low"].rolling(channel_window, min_periods=channel_window).min()

    channel_range = channel_high - channel_low
    # fracción de retroceso desde el máximo del canal, medida hacia abajo
    retrace_from_high = (channel_high - close) / channel_range.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["trend_ma"] = trend_ma
    out["channel_high"] = channel_high
    out["channel_low"] = channel_low
    out["channel_range"] = channel_range
    out["retrace_from_high"] = retrace_from_high
    return out


def generate_signals(df, trend_window, channel_window, pullback_pct, hold_max):
    close = df["close"]
    ind = indicators(df, trend_window, channel_window, pullback_pct, hold_max)

    trend_ma = ind["trend_ma"]
    channel_high = ind["channel_high"]
    retrace_from_high = ind["retrace_from_high"]

    uptrend = close > trend_ma
    pullback_met = retrace_from_high >= pullback_pct

    entry_signal = (uptrend & pullback_met).fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.to_numpy()
    trend_ma_vals = trend_ma.to_numpy()
    channel_high_vals = channel_high.to_numpy()
    entry_signal_vals = entry_signal.to_numpy()

    in_position = False
    entry_idx = 0
    reference_high = np.nan

    for i in range(n):
        if not in_position:
            if entry_signal_vals[i]:
                entries[i] = True
                in_position = True
                entry_idx = i
                # máximo de las channel_window barras previas a la entrada
                reference_high = channel_high_vals[i]
        else:
            bars_held = i - entry_idx
            price = close_vals[i]
            ma = trend_ma_vals[i]

            breakout = (not np.isnan(reference_high)) and (price > reference_high)
            invalidated = (not np.isnan(ma)) and (price < ma)
            timed_out = bars_held >= hold_max

            if breakout or invalidated or timed_out:
                exits[i] = True
                in_position = False
                reference_high = np.nan

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits