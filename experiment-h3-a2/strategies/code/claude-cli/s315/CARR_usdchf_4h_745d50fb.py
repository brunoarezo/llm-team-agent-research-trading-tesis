import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_len": (10, 60, "int"),
    "atr_n": (5, 30, "int"),
    "pullback_atr": (0.3, 2.5, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, ma_len, atr_n, pullback_atr, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma = close.rolling(ma_len).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    rolling_max_close = close.rolling(ma_len).max()
    pullback_from_high = rolling_max_close - close
    pullback_in_atr = pullback_from_high / atr

    uptrend = close > ma
    turn_up = close > df["open"]

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["atr"] = atr
    out["rolling_max_close"] = rolling_max_close
    out["pullback_from_high"] = pullback_from_high
    out["pullback_in_atr"] = pullback_in_atr
    out["uptrend"] = uptrend.astype(float)
    out["turn_up"] = turn_up.astype(float)
    return out


def generate_signals(df, ma_len, atr_n, pullback_atr, hold_max):
    ind = indicators(df, ma_len, atr_n, pullback_atr, hold_max)
    close = df["close"]

    uptrend = ind["uptrend"] > 0.5
    turn_up = ind["turn_up"] > 0.5
    enough_pullback = ind["pullback_in_atr"] >= pullback_atr

    entries = uptrend & enough_pullback & turn_up
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    ref_max_close = np.nan

    for i in range(n):
        if not in_position:
            if entries.iloc[i]:
                in_position = True
                entry_idx = i
                ref_max_close = ind["rolling_max_close"].iloc[i]
                entries.iloc[i] = True
        else:
            entries.iloc[i] = False
            bars_held = i - entry_idx
            exit_signal = False

            if not np.isnan(ref_max_close) and close.iloc[i] > ref_max_close:
                exit_signal = True
            if bars_held >= hold_max:
                exit_signal = True

            if exit_signal:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                ref_max_close = np.nan

    return entries, exits