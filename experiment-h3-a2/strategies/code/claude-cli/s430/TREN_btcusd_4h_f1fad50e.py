import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_len": (50, 400, "int"),
    "exit_ma_len": (10, 60, "int"),
    "act_short": (4, 24, "int"),
    "act_long": (40, 220, "int"),
    "act_max": (0.6, 1.3, "float"),
}


def indicators(df, ma_len, exit_ma_len, act_short, act_long, act_max):
    close = df["close"]
    volume = df["volume"]
    open_ = df["open"]

    ma = close.rolling(ma_len, min_periods=ma_len).mean()
    ma_prev5 = ma.shift(5)
    ma_rising = ma > ma_prev5

    exit_ma = close.rolling(exit_ma_len, min_periods=exit_ma_len).mean()

    act_short_avg = volume.rolling(act_short, min_periods=act_short).mean()
    act_long_avg = volume.rolling(act_long, min_periods=act_long).mean()
    relative_activity = act_short_avg / act_long_avg

    quiet_tape = relative_activity < act_max
    aggressive_tape = relative_activity > (1.6 * act_max)
    bar_down = close < open_

    trend_up = close > ma

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["ma_prev5"] = ma_prev5
    out["ma_rising"] = ma_rising.astype(float)
    out["exit_ma"] = exit_ma
    out["relative_activity"] = relative_activity
    out["quiet_tape"] = quiet_tape.astype(float)
    out["aggressive_tape"] = aggressive_tape.astype(float)
    out["trend_up"] = trend_up.astype(float)
    out["bar_down"] = bar_down.astype(float)
    return out


def generate_signals(df, ma_len, exit_ma_len, act_short, act_long, act_max):
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    ma = close.rolling(ma_len, min_periods=ma_len).mean()
    ma_prev5 = ma.shift(5)
    ma_rising = ma > ma_prev5

    exit_ma = close.rolling(exit_ma_len, min_periods=exit_ma_len).mean()

    act_short_avg = volume.rolling(act_short, min_periods=act_short).mean()
    act_long_avg = volume.rolling(act_long, min_periods=act_long).mean()
    relative_activity = act_short_avg / act_long_avg

    quiet_tape = relative_activity < act_max
    aggressive_tape = relative_activity > (1.6 * act_max)
    bar_down = close < open_

    trend_up = close > ma

    entry_signal = trend_up & ma_rising & quiet_tape
    exit_signal_ma = close < exit_ma
    exit_signal_tape = aggressive_tape & bar_down

    entries = entry_signal.shift(1).fillna(False).astype(bool)
    exits = (exit_signal_ma | exit_signal_tape).shift(1).fillna(False).astype(bool)

    return entries, exits