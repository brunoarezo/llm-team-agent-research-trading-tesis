import pandas as pd
import numpy as np

PARAM_SPACE = {
    "fast_n": (5, 30, "int"),
    "slow_n": (30, 100, "int"),
    "look_n": (10, 40, "int"),
    "dip_atr": (0.3, 1.5, "float"),
    "atr_n": (7, 21, "int"),
}


def _atr(df, atr_n):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(atr_n).mean()


def indicators(df, fast_n, slow_n, look_n, dip_atr, atr_n):
    fast_ma = df["close"].rolling(fast_n).mean()
    slow_ma = df["close"].rolling(slow_n).mean()
    atr = _atr(df, atr_n)
    rolling_high = df["high"].rolling(look_n).max()
    dip = rolling_high - df["close"]
    dip_in_atr = dip / atr

    out = pd.DataFrame(index=df.index)
    out["fast_ma"] = fast_ma
    out["slow_ma"] = slow_ma
    out["atr"] = atr
    out["rolling_high"] = rolling_high
    out["dip"] = dip
    out["dip_in_atr"] = dip_in_atr
    out["carry_regime"] = df["close"] > slow_ma
    return out


def generate_signals(df, fast_n, slow_n, look_n, dip_atr, atr_n):
    ind = indicators(df, fast_n, slow_n, look_n, dip_atr, atr_n)

    carry_regime = ind["carry_regime"]
    below_fast = df["close"] < ind["fast_ma"]
    dip_ok = (ind["dip_in_atr"] >= dip_atr) & (ind["dip_in_atr"] <= 3.0)

    entries = (carry_regime & below_fast & dip_ok).fillna(False)

    back_above_fast = df["close"] > ind["fast_ma"]
    regime_broken = ~carry_regime

    n = len(df)
    entries_arr = entries.to_numpy()
    exit_signal_arr = (back_above_fast | regime_broken).fillna(True).to_numpy()

    exits_arr = np.zeros(n, dtype=bool)
    in_position = False
    bars_in_trade = 0
    max_hold = 30

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if exit_signal_arr[i] or bars_in_trade >= max_hold:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
        if not in_position and entries_arr[i]:
            in_position = True
            bars_in_trade = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits