import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_bars": (20, 150, "int"),
    "fast_atr": (5, 25, "int"),
    "slow_atr": (30, 100, "int"),
    "exp_k": (0.9, 1.6, "float"),
    "stop_atr": (1.0, 3.5, "float"),
}


def _atr(high, low, close, length):
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0 / length, adjust=False, min_periods=length).mean()


def indicators(df, ma_bars, fast_atr, slow_atr, exp_k, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma = close.rolling(ma_bars, min_periods=ma_bars).mean()
    atr_fast = _atr(high, low, close, fast_atr)
    atr_slow = _atr(high, low, close, slow_atr)
    ratio = atr_fast / atr_slow
    close_shift_fast = close.shift(fast_atr)

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["atr_fast"] = atr_fast
    out["atr_slow"] = atr_slow
    out["atr_ratio"] = ratio
    out["exp_threshold"] = exp_k
    out["close_shift_fast"] = close_shift_fast
    out["direction_up"] = (close > sma).astype(float)
    out["expansion"] = (ratio > exp_k).astype(float)
    out["rising"] = (close > close_shift_fast).astype(float)
    return out


def generate_signals(df, ma_bars, fast_atr, slow_atr, exp_k, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma = close.rolling(ma_bars, min_periods=ma_bars).mean()
    atr_fast = _atr(high, low, close, fast_atr)
    atr_slow = _atr(high, low, close, slow_atr)
    close_shift_fast = close.shift(fast_atr)

    direction_up = close > sma
    expansion = atr_fast > (exp_k * atr_slow)
    rising = close > close_shift_fast

    valid = sma.notna() & atr_fast.notna() & atr_slow.notna() & close_shift_fast.notna()

    entry_cond = direction_up & expansion & rising & valid

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = np.nan

    close_vals = close.to_numpy()
    sma_vals = sma.to_numpy()
    atr_fast_vals = atr_fast.to_numpy()
    atr_slow_vals = atr_slow.to_numpy()
    entry_cond_vals = entry_cond.to_numpy()
    valid_vals = valid.to_numpy()

    entries_vals = np.zeros(n, dtype=bool)
    exits_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entry_cond_vals[i]:
                entries_vals[i] = True
                in_position = True
                entry_price = close_vals[i]
        else:
            if not valid_vals[i]:
                continue
            contraction = atr_fast_vals[i] <= atr_slow_vals[i]
            lost_direction = close_vals[i] < sma_vals[i]
            stop_hit = close_vals[i] <= (entry_price - stop_atr * atr_slow_vals[i])
            if contraction or lost_direction or stop_hit:
                exits_vals[i] = True
                in_position = False
                entry_price = np.nan

    entries = pd.Series(entries_vals, index=df.index)
    exits = pd.Series(exits_vals, index=df.index)

    return entries, exits