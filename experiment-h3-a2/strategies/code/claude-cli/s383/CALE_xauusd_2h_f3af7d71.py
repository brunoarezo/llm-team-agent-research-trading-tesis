import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "atr_n": (20, 120, "int"),
    "atr_pct": (40.0, 80.0, "float"),
    "ma_m": (40, 250, "int"),
    "hold_h": (2, 14, "int"),
    "exit_lookback": (1, 5, "int"),
}


def _atr(df, n):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(window=n, min_periods=n).mean()


def indicators(df, atr_n, atr_pct, ma_m, hold_h, exit_lookback):
    atr = _atr(df, atr_n)
    atr_threshold = atr.rolling(window=500, min_periods=atr_n).quantile(atr_pct / 100.0)
    ma = df["close"].rolling(window=ma_m, min_periods=ma_m).mean()

    weekday = df.index.weekday  # Monday=0, Tuesday=1
    is_target_day = pd.Series((weekday == 0) | (weekday == 1), index=df.index)
    day_change = pd.Series(weekday, index=df.index).ne(pd.Series(weekday, index=df.index).shift(1))
    is_first_bar_of_day = day_change & is_target_day

    low_vol = atr <= atr_threshold
    above_ma = df["close"] > ma

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_threshold"] = atr_threshold
    out["ma"] = ma
    out["low_vol"] = low_vol.astype(float)
    out["above_ma"] = above_ma.astype(float)
    out["is_first_bar_of_target_day"] = is_first_bar_of_day.astype(float)
    return out


def generate_signals(df, atr_n, atr_pct, ma_m, hold_h, exit_lookback):
    ind = indicators(df, atr_n, atr_pct, ma_m, hold_h, exit_lookback)

    entry_condition = (
        (ind["is_first_bar_of_target_day"] > 0)
        & (ind["low_vol"] > 0)
        & (ind["above_ma"] > 0)
    )
    entries = entry_condition.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_positions = np.where(entries.values)[0]
    low_values = df["low"].values
    close_values = df["close"].values

    for pos in entry_positions:
        # Time-based exit: h bars after entry
        time_exit_pos = pos + hold_h
        if time_exit_pos < n:
            exits.iloc[time_exit_pos] = True

        # Stop-based exit: close falls below the min low of the
        # exit_lookback bars immediately preceding the entry bar.
        lookback_start = max(0, pos - exit_lookback)
        if lookback_start < pos:
            stop_level = low_values[lookback_start:pos].min()
            for j in range(pos + 1, min(time_exit_pos, n) if time_exit_pos < n else n):
                if close_values[j] < stop_level:
                    exits.iloc[j] = True
                    break

    return entries, exits