import pandas as pd
import numpy as np

PARAM_SPACE = {
    "slow_ma": (60, 240, "int"),
    "lookback": (10, 60, "int"),
    "atr_len": (7, 30, "int"),
    "pullback_atr": (0.5, 2.0, "float"),
    "hold_bars": (5, 40, "int"),
}


def indicators(df, slow_ma, lookback, atr_len, pullback_atr, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    sma_slow = close.rolling(slow_ma).mean()
    sma_slow_shifted = sma_slow.shift(slow_ma // 2)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_len).mean()

    rolling_max_high = high.rolling(lookback).max()
    pullback_depth_atr = (rolling_max_high - close) / atr

    slope_positive = (close > sma_slow) & (sma_slow > sma_slow_shifted)

    out = pd.DataFrame(index=df.index)
    out["sma_slow"] = sma_slow
    out["sma_slow_shifted"] = sma_slow_shifted
    out["atr"] = atr
    out["rolling_max_high"] = rolling_max_high
    out["pullback_depth_atr"] = pullback_depth_atr
    out["slope_positive"] = slope_positive.astype(float)
    return out


def generate_signals(df, slow_ma, lookback, atr_len, pullback_atr, hold_bars):
    ind = indicators(df, slow_ma, lookback, atr_len, pullback_atr, hold_bars)
    close = df["close"]

    slope_positive = ind["slope_positive"] > 0.5
    pullback_trigger = ind["pullback_depth_atr"] >= pullback_atr

    raw_entry = slope_positive & pullback_trigger
    entries = raw_entry.shift(1, fill_value=False)

    # Nivel de recuperación objetivo: el rolling_max previo al retroceso,
    # calculado como el rolling_max vigente en la barra de disparo de la
    # entrada (una barra antes de la entrada efectiva), para no usar
    # información futura.
    target_level = ind["rolling_max_high"].shift(1)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    target = np.nan

    close_vals = close.values
    target_vals = target_level.values
    entries_vals = entries.values

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            if close_vals[i] >= target or bars_held >= hold_bars:
                exits.iloc[i] = True
                in_position = False

        if not in_position and entries_vals[i]:
            in_position = True
            entry_idx = i
            target = target_vals[i]

    return entries, exits