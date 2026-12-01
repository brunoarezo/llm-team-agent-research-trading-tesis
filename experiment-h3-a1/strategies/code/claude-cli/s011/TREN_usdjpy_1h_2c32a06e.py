import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_bars": (200, 800, "int"),
    "pullback_bars": (3, 15, "int"),
    "max_hold_bars": (5, 60, "int"),
}


def indicators(df, trend_bars, pullback_bars, max_hold_bars):
    sma_trend = df["close"].rolling(trend_bars, min_periods=trend_bars).mean()

    # Nivel de referencia de la ventana de retroceso, calculado con barras
    # PREVIAS a la actual (shift(1)) para no usar información futura.
    lowest_prior_low = (
        df["low"].rolling(pullback_bars, min_periods=pullback_bars).min().shift(1)
    )
    highest_prior_high = (
        df["high"].rolling(pullback_bars, min_periods=pullback_bars).max().shift(1)
    )

    uptrend = df["close"] > sma_trend
    pullback = df["close"] < lowest_prior_low
    new_local_high = df["close"] > highest_prior_high
    below_trend = df["close"] < sma_trend

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["lowest_prior_low"] = lowest_prior_low
    out["highest_prior_high"] = highest_prior_high
    out["uptrend"] = uptrend.astype(float)
    out["pullback"] = pullback.astype(float)
    out["new_local_high"] = new_local_high.astype(float)
    out["below_trend"] = below_trend.astype(float)
    return out


def generate_signals(df, trend_bars, pullback_bars, max_hold_bars):
    ind = indicators(df, trend_bars, pullback_bars, max_hold_bars)

    raw_entry = (ind["uptrend"] > 0) & (ind["pullback"] > 0)
    raw_exit_signal = (ind["new_local_high"] > 0) | (ind["below_trend"] > 0)

    raw_entry = raw_entry.fillna(False).to_numpy()
    raw_exit_signal = raw_exit_signal.fillna(False).to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if not in_position:
            if raw_entry[i]:
                entries[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            if raw_exit_signal[i] or bars_in_trade >= max_hold_bars:
                exits[i] = True
                in_position = False
                bars_in_trade = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits