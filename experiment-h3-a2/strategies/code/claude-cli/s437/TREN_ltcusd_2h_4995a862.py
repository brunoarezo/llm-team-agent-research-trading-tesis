import pandas as pd
import numpy as np

PARAM_SPACE = {
    "fast_ma": (5, 60, "int"),
    "slow_ma": (40, 360, "int"),
    "confirm_bars": (1, 10, "int"),
    "exit_buffer_atr": (0.0, 3.0, "float"),
}


def _atr(df, period):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(period, min_periods=period).mean()


def indicators(df, fast_ma, slow_ma, confirm_bars, exit_buffer_atr):
    close = df["close"]

    fast = close.rolling(fast_ma, min_periods=fast_ma).mean()
    slow = close.rolling(slow_ma, min_periods=slow_ma).mean()
    atr = _atr(df, 30)

    above_slow = close > slow
    persist_count = above_slow.rolling(confirm_bars, min_periods=confirm_bars).sum()
    persistent_above = persist_count >= confirm_bars

    exit_level = slow - exit_buffer_atr * atr

    out = pd.DataFrame(index=df.index)
    out["fast_ma"] = fast
    out["slow_ma"] = slow
    out["atr30"] = atr
    out["exit_level"] = exit_level
    out["persist_count"] = persist_count
    out["fast_above_slow"] = (fast > slow).astype(float)
    out["persistent_above"] = persistent_above.astype(float)

    return out


def generate_signals(df, fast_ma, slow_ma, confirm_bars, exit_buffer_atr):
    ind = indicators(df, fast_ma, slow_ma, confirm_bars, exit_buffer_atr)
    close = df["close"]

    fast_above_slow = ind["fast_ma"] > ind["slow_ma"]
    persistent_above = ind["persistent_above"] > 0.5

    long_condition = fast_above_slow & persistent_above
    long_condition = long_condition.fillna(False)

    valid_exit = ind["exit_level"].notna()
    exit_condition = (close < ind["exit_level"]) & valid_exit
    exit_condition = exit_condition.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    for i in range(len(df)):
        if not in_position:
            if long_condition.iloc[i]:
                entries.iloc[i] = True
                in_position = True
        else:
            if exit_condition.iloc[i]:
                exits.iloc[i] = True
                in_position = False

    return entries, exits