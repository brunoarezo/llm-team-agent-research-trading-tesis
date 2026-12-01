import pandas as pd
import numpy as np

PARAM_SPACE = {
    "fast_ma": (5, 30, "int"),
    "slow_ma": (40, 120, "int"),
    "atr_mult": (0.6, 2.0, "float"),
    "atr_mult_stop": (2.0, 5.0, "float"),
    "hold_max": (5, 40, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, fast_ma, slow_ma, atr_mult, atr_mult_stop, hold_max):
    close = df["close"]

    fast_sma = close.rolling(fast_ma).mean()
    slow_sma = close.rolling(slow_ma).mean()

    tr = _true_range(df)
    atr = tr.rolling(14).mean()

    uptrend = (close > slow_sma).astype(float)
    pullback = (close < fast_sma).astype(float)
    orderly_range = (tr < atr_mult * atr).astype(float)
    disruption = (tr > atr_mult_stop * atr).astype(float)

    out = pd.DataFrame(index=df.index)
    out["fast_sma"] = fast_sma
    out["slow_sma"] = slow_sma
    out["true_range"] = tr
    out["atr"] = atr
    out["uptrend"] = uptrend
    out["pullback"] = pullback
    out["orderly_range"] = orderly_range
    out["disruption"] = disruption
    return out


def generate_signals(df, fast_ma, slow_ma, atr_mult, atr_mult_stop, hold_max):
    close = df["close"]

    fast_sma = close.rolling(fast_ma).mean()
    slow_sma = close.rolling(slow_ma).mean()

    tr = _true_range(df)
    atr = tr.rolling(14).mean()

    valid = fast_sma.notna() & slow_sma.notna() & atr.notna() & tr.notna()

    uptrend = close > slow_sma
    pullback = close < fast_sma
    orderly_range = tr < (atr_mult * atr)

    entries_raw = uptrend & pullback & orderly_range & valid

    pullback_closed = close > fast_sma
    disruption = tr > (atr_mult_stop * atr)
    disruption = disruption.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    entries_raw_vals = entries_raw.values
    pullback_closed_vals = pullback_closed.values
    disruption_vals = disruption.values
    valid_vals = valid.values

    for i in range(n):
        if not in_position:
            if valid_vals[i] and entries_raw_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            exit_signal = bool(pullback_closed_vals[i]) or bool(disruption_vals[i]) or (bars_held >= hold_max)
            if exit_signal:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0

    return entries, exits