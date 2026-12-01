import pandas as pd
import numpy as np

PARAM_SPACE = {
    "down_streak": (2, 6, "int"),
    "drop_atr": (0.3, 2.5, "float"),
    "trend_ma": (20, 220, "int"),
    "max_hold": (2, 14, "int"),
}


def _atr(df, period=14):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(period, min_periods=period).mean()


def indicators(df, down_streak, drop_atr, trend_ma, max_hold):
    close = df["close"]

    atr14 = _atr(df, 14)

    is_down = (close < close.shift(1)).astype(int)
    streak_break = is_down == 0
    streak_group = streak_break.cumsum()
    down_run = is_down.groupby(streak_group).cumsum()

    close_before_streak = close.shift(down_streak)
    drop_move = close_before_streak - close
    drop_threshold = drop_atr * atr14

    sma_trend = close.rolling(trend_ma, min_periods=trend_ma).mean()

    out = pd.DataFrame(index=df.index)
    out["atr14"] = atr14
    out["down_run"] = down_run
    out["drop_move"] = drop_move
    out["drop_threshold"] = drop_threshold
    out["sma_trend"] = sma_trend
    out["close"] = close
    return out


def generate_signals(df, down_streak, drop_atr, trend_ma, max_hold):
    ind = indicators(df, down_streak, drop_atr, trend_ma, max_hold)

    close = df["close"]
    high = df["high"]

    cond_streak = ind["down_run"] >= down_streak
    cond_drop = ind["drop_move"] >= ind["drop_threshold"]
    cond_trend = close > ind["sma_trend"]

    entries = (cond_streak & cond_drop & cond_trend).fillna(False)

    prev_high = high.shift(1)
    exit_signal = (close > prev_high).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1

    entries_arr = entries.to_numpy()
    exit_signal_arr = exit_signal.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            if exit_signal_arr[i]:
                exits_arr[i] = True
                in_position = False
            elif bars_held >= max_hold:
                exits_arr[i] = True
                in_position = False
        if not in_position and entries_arr[i]:
            in_position = True
            entry_idx = i

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits