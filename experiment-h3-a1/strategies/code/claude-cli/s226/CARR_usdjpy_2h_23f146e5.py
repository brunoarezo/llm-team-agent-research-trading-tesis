import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_ma": (10, 60, "int"),
    "retro_min": (0.1, 1.5, "float"),
    "retro_max": (0.8, 4.0, "float"),
    "n_atr": (5, 30, "int"),
    "hold_max": (5, 60, "int"),
}


def _atr(df, n_atr):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(n_atr, min_periods=n_atr).mean()


def indicators(df, n_ma, retro_min, retro_max, n_atr, hold_max):
    close = df["close"]

    ma = close.rolling(n_ma, min_periods=n_ma).mean()
    ma_prev = ma.shift(n_ma)
    atr = _atr(df, n_atr)

    roll_max_close = close.rolling(n_ma, min_periods=n_ma).max()
    pullback_atr = (roll_max_close - close) / atr

    ma_slope_up = (close > ma) & (ma > ma_prev)
    in_zone = (pullback_atr >= retro_min) & (pullback_atr <= retro_max)

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["ma_prev"] = ma_prev
    out["atr"] = atr
    out["roll_max_close"] = roll_max_close
    out["pullback_atr"] = pullback_atr
    out["ma_slope_up"] = ma_slope_up.astype(float)
    out["in_zone"] = in_zone.astype(float)
    return out


def generate_signals(df, n_ma, retro_min, retro_max, n_atr, hold_max):
    close = df["close"]

    ma = close.rolling(n_ma, min_periods=n_ma).mean()
    ma_prev = ma.shift(n_ma)
    atr = _atr(df, n_atr)

    roll_max_close = close.rolling(n_ma, min_periods=n_ma).max()
    pullback_atr = (roll_max_close - close) / atr

    ma_slope_up = (close > ma) & (ma > ma_prev)
    in_zone = (pullback_atr >= retro_min) & (pullback_atr <= retro_max)

    valid = ma.notna() & ma_prev.notna() & atr.notna() & roll_max_close.notna()

    entries = ma_slope_up & in_zone & valid
    entries = entries.fillna(False)

    n = len(df)
    close_vals = close.to_numpy()
    ma_vals = ma.to_numpy()
    target_vals = roll_max_close.to_numpy()
    entries_vals = entries.to_numpy()

    exits_vals = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    target = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            hit_target = (not np.isnan(close_vals[i])) and (not np.isnan(target)) and (close_vals[i] > target)
            below_ma = (not np.isnan(ma_vals[i])) and (close_vals[i] < ma_vals[i])
            timed_out = bars_held >= hold_max

            if hit_target or below_ma or timed_out:
                exits_vals[i] = True
                in_position = False
                target = np.nan

        if (not in_position) and entries_vals[i]:
            in_position = True
            entry_idx = i
            target = target_vals[i]

    exits = pd.Series(exits_vals, index=df.index)

    return entries, exits