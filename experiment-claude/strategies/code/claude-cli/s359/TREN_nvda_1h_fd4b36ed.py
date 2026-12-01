import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_len": (10, 60, "int"),
    "pullback_bars": (2, 6, "int"),
    "atr_mult": (0.5, 3.0, "float"),
    "exit_atr": (0.5, 4.0, "float"),
    "hold_max": (3, 30, "int"),
}


def _atr(df, length=14):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1.0 / 14, min_periods=14, adjust=False).mean()
    return atr


def indicators(df, sma_len, pullback_bars, atr_mult, exit_atr, hold_max):
    close = df["close"]
    low = df["low"]

    sma = close.rolling(sma_len, min_periods=sma_len).mean()
    atr = _atr(df, 14)

    close_shifted = close.shift(pullback_bars)
    pullback_depth = close - low.rolling(pullback_bars, min_periods=pullback_bars).min()

    uptrend = close > sma
    pullback_condition = close < close_shifted
    contained = pullback_depth <= (atr_mult * atr)

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["atr"] = atr
    out["close_shifted"] = close_shifted
    out["pullback_depth"] = pullback_depth
    out["uptrend"] = uptrend.astype(float)
    out["pullback_condition"] = pullback_condition.astype(float)
    out["contained"] = contained.astype(float)

    return out


def generate_signals(df, sma_len, pullback_bars, atr_mult, exit_atr, hold_max):
    close = df["close"]
    ind = indicators(df, sma_len, pullback_bars, atr_mult, exit_atr, hold_max)

    sma = ind["sma"]
    atr = ind["atr"]

    uptrend = close > sma
    pullback_condition = close < ind["close_shifted"]
    contained = ind["pullback_depth"] <= (atr_mult * atr)

    valid = sma.notna() & atr.notna() & ind["close_shifted"].notna()

    entries = uptrend & pullback_condition & contained & valid
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    sma_vals = sma.values
    atr_vals = atr.values
    entries_vals = entries.values

    in_position = False
    entry_idx = -1
    entry_close = np.nan
    target_price = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            structure_broken = (not np.isnan(sma_vals[i])) and (close_vals[i] < sma_vals[i])
            tp_hit = (not np.isnan(target_price)) and (close_vals[i] > target_price)
            time_hit = bars_held >= hold_max

            if tp_hit or time_hit or structure_broken:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_close = np.nan
                target_price = np.nan
                continue

        if (not in_position) and entries_vals[i]:
            in_position = True
            entry_idx = i
            entry_close = close_vals[i]
            if not np.isnan(atr_vals[i]):
                target_price = entry_close + exit_atr * atr_vals[i]
            else:
                target_price = np.nan

    return entries, exits