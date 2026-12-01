import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_n": (50, 200, "int"),
    "slope_n": (5, 40, "int"),
    "pullback_n": (3, 15, "int"),
    "hold_bars": (5, 40, "int"),
}


def indicators(df, trend_n, slope_n, pullback_n, hold_bars):
    close = df["close"]
    low = df["low"]

    sma_trend = close.rolling(trend_n).mean()
    sma_trend_shifted = sma_trend.shift(slope_n)
    slope = sma_trend - sma_trend_shifted

    # Minimo de las pullback_n barras PREVIAS a la actual (sin mirar el futuro)
    local_min_prev = low.shift(1).rolling(pullback_n).min()

    trend_up = (close > sma_trend) & (sma_trend > sma_trend_shifted)
    pullback_touch = low <= local_min_prev

    entries_raw = (trend_up & pullback_touch).fillna(False)
    trend_break = (close < sma_trend).fillna(False)

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["sma_trend_shifted"] = sma_trend_shifted
    out["slope"] = slope
    out["local_min_prev"] = local_min_prev
    out["trend_up"] = trend_up.astype(float)
    out["pullback_touch"] = pullback_touch.astype(float)
    out["entries_raw"] = entries_raw.astype(float)
    out["trend_break"] = trend_break.astype(float)
    return out


def generate_signals(df, trend_n, slope_n, pullback_n, hold_bars):
    ind = indicators(df, trend_n, slope_n, pullback_n, hold_bars)

    entries_raw = ind["entries_raw"].astype(bool).to_numpy()
    trend_break = ind["trend_break"].astype(bool).to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_since_entry = 0

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            time_exit = bars_since_entry >= hold_bars
            if trend_break[i] or time_exit:
                exits[i] = True
                in_position = False
                bars_since_entry = 0
                continue  # no reentrar en la misma barra del cierre

        if (not in_position) and entries_raw[i]:
            entries[i] = True
            in_position = True
            bars_since_entry = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits