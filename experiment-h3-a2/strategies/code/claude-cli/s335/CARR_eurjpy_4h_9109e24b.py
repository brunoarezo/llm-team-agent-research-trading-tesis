import pandas as pd
import numpy as np

PARAM_SPACE = {
    "fast_ma": (5, 25, "int"),
    "slow_ma": (30, 100, "int"),
    "pullback_bars": (2, 8, "int"),
    "depth_pct": (0.001, 0.02, "float"),
    "hold_bars": (10, 60, "int"),
}


def indicators(df, fast_ma, slow_ma, pullback_bars, depth_pct, hold_bars):
    close = df["close"]

    sma_fast = close.rolling(fast_ma).mean()
    sma_slow = close.rolling(slow_ma).mean()

    uptrend_structure = (close > sma_slow) & (sma_fast > sma_slow)

    close_prev = close.shift(1)
    close_ref = close.shift(1 + pullback_bars)
    recent_pullback = close_prev < close_ref

    dip_level = sma_fast * (1 - depth_pct)
    shallow_dip = close > dip_level

    out = pd.DataFrame(index=df.index)
    out["sma_fast"] = sma_fast
    out["sma_slow"] = sma_slow
    out["uptrend_structure"] = uptrend_structure.astype(float)
    out["close_prev"] = close_prev
    out["close_ref"] = close_ref
    out["recent_pullback"] = recent_pullback.astype(float)
    out["dip_level"] = dip_level
    out["shallow_dip"] = shallow_dip.astype(float)

    return out


def generate_signals(df, fast_ma, slow_ma, pullback_bars, depth_pct, hold_bars):
    close = df["close"]

    sma_fast = close.rolling(fast_ma).mean()
    sma_slow = close.rolling(slow_ma).mean()

    uptrend_structure = (close > sma_slow) & (sma_fast > sma_slow)

    close_prev = close.shift(1)
    close_ref = close.shift(1 + pullback_bars)
    recent_pullback = close_prev < close_ref

    dip_level = sma_fast * (1 - depth_pct)
    shallow_dip = close > dip_level

    entries = uptrend_structure & recent_pullback & shallow_dip
    entries = entries.fillna(False)

    # Objetivo de continuación: close supera el máximo de las pullback_bars
    # barras previas a la barra de entrada (excluyendo la barra actual).
    prior_high = df["high"].shift(1).rolling(pullback_bars).max()
    target_hit = close > prior_high

    structure_break = close < sma_slow

    exits = pd.Series(False, index=df.index)
    in_position = False
    bars_held = 0
    entry_positions = np.where(entries.to_numpy())[0]
    entry_set = set(entry_positions.tolist())

    n = len(df)
    target_arr = target_hit.fillna(False).to_numpy()
    break_arr = structure_break.fillna(False).to_numpy()

    for i in range(n):
        if in_position:
            bars_held += 1
            if target_arr[i] or break_arr[i] or bars_held >= hold_bars:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
        if not in_position and i in entry_set:
            in_position = True
            bars_held = 0

    return entries, exits