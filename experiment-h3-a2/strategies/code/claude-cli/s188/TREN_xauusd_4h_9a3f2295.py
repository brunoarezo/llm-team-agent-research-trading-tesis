import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (10, 100, "int"),
    "pull_atr": (0.5, 3.0, "float"),
    "swing_n": (10, 40, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, ma_n, pull_atr, swing_n, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]

    prev_close = close.shift(1)

    sma = close.rolling(ma_n).mean()
    sma_slope = sma - sma.shift(10)

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14).mean()

    # Máximo de las swing_n barras previas a la actual (no incluye la barra actual)
    swing_high = high.rolling(swing_n).max().shift(1)

    pullback_depth = swing_high - close
    pullback_atr = pullback_depth / atr

    bullish_bar = ((close > open_) & (close > prev_close)).astype(float)

    out = pd.DataFrame(
        {
            "sma": sma,
            "sma_slope": sma_slope,
            "atr": atr,
            "swing_high": swing_high,
            "pullback_depth": pullback_depth,
            "pullback_atr": pullback_atr,
            "bullish_bar": bullish_bar,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ma_n, pull_atr, swing_n, hold_max):
    ind = indicators(df, ma_n, pull_atr, swing_n, hold_max)
    close = df["close"]

    regime_up = (close > ind["sma"]) & (ind["sma_slope"] > 0)
    pullback = ind["pullback_atr"] >= pull_atr
    confirm = ind["bullish_bar"] > 0.5

    raw_entry = (regime_up & pullback & confirm).fillna(False)

    exit_breakout = (close > ind["swing_high"]).fillna(False)
    exit_ma = (close < ind["sma"]).fillna(False)

    n = len(df)
    entries_vals = np.zeros(n, dtype=bool)
    exits_vals = np.zeros(n, dtype=bool)

    raw_entry_vals = raw_entry.to_numpy()
    exit_breakout_vals = exit_breakout.to_numpy()
    exit_ma_vals = exit_ma.to_numpy()

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if exit_breakout_vals[i] or exit_ma_vals[i] or bars_in_trade >= hold_max:
                exits_vals[i] = True
                in_position = False
                bars_in_trade = 0
        else:
            if raw_entry_vals[i]:
                entries_vals[i] = True
                in_position = True
                bars_in_trade = 0

    entries = pd.Series(entries_vals, index=df.index)
    exits = pd.Series(exits_vals, index=df.index)

    return entries, exits