import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_long": (100, 400, "int"),
    "n_short": (10, 50, "int"),
    "exit_k": (0.2, 2.5, "float"),
    "atr_period": (7, 28, "int"),
    "hold_max": (20, 200, "int"),
}


def indicators(df, n_long, n_short, exit_k, atr_period, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_long = close.rolling(n_long, min_periods=n_long).mean()
    sma_short = close.rolling(n_short, min_periods=n_short).mean()

    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()

    exit_level = sma_short + exit_k * atr

    out = pd.DataFrame(index=df.index)
    out["sma_long"] = sma_long
    out["sma_short"] = sma_short
    out["atr"] = atr
    out["exit_level"] = exit_level
    out["close"] = close
    return out


def generate_signals(df, n_long, n_short, exit_k, atr_period, hold_max):
    ind = indicators(df, n_long, n_short, exit_k, atr_period, hold_max)
    close = df["close"]

    sma_long = ind["sma_long"]
    sma_short = ind["sma_short"]
    exit_level = ind["exit_level"]

    prev_close = close.shift(1)
    prev_sma_short = sma_short.shift(1)

    regime_ok = close > sma_long
    pullback_now = close <= sma_short
    pullback_first_cross = prev_close > prev_sma_short

    entries = regime_ok & pullback_now & pullback_first_cross
    entries = entries.fillna(False)

    exit_recover = close > exit_level
    exit_regime_loss = close < sma_long

    exits_signal = (exit_recover | exit_regime_loss).fillna(False)

    n = len(df)
    entries_arr = entries.to_numpy()
    exits_signal_arr = exits_signal.to_numpy()

    final_entries = np.zeros(n, dtype=bool)
    final_exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_position = 0

    for i in range(n):
        if not in_position:
            if entries_arr[i]:
                final_entries[i] = True
                in_position = True
                bars_in_position = 0
        else:
            bars_in_position += 1
            if exits_signal_arr[i] or bars_in_position >= hold_max:
                final_exits[i] = True
                in_position = False
                bars_in_position = 0

    entries_out = pd.Series(final_entries, index=df.index)
    exits_out = pd.Series(final_exits, index=df.index)

    return entries_out, exits_out