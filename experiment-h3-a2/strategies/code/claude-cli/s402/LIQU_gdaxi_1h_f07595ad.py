import pandas as pd
import numpy as np

PARAM_SPACE = {
    "drop_bars": (2, 6, "int"),
    "drop_atr": (0.5, 3.0, "float"),
    "atr_window": (10, 50, "int"),
    "trend_window": (50, 250, "int"),
    "max_hold": (3, 20, "int"),
}


def _atr(df, window):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(window, min_periods=window).mean()


def indicators(df, drop_bars, drop_atr, atr_window, trend_window, max_hold):
    atr = _atr(df, atr_window)
    cum_drop = df["close"] - df["close"].shift(drop_bars)
    cum_drop_atr = cum_drop / atr

    rng = df["high"] - df["low"]
    close_pos = (df["close"] - df["low"]) / rng.replace(0, np.nan)

    trend_ma = df["close"].rolling(trend_window, min_periods=trend_window).mean()

    high_ref = df["high"].shift(1).rolling(drop_bars, min_periods=drop_bars).max()

    out = pd.DataFrame({
        "atr": atr,
        "cum_drop_atr": cum_drop_atr,
        "close_pos": close_pos,
        "trend_ma": trend_ma,
        "high_ref": high_ref,
    }, index=df.index)
    return out


def generate_signals(df, drop_bars, drop_atr, atr_window, trend_window, max_hold):
    ind = indicators(df, drop_bars, drop_atr, atr_window, trend_window, max_hold)

    cond_drop = ind["cum_drop_atr"] < -drop_atr
    cond_close_high = ind["close_pos"] > 0.66
    cond_trend = df["close"] > ind["trend_ma"]

    entries = (cond_drop & cond_close_high & cond_trend).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    high_ref_arr = ind["high_ref"].to_numpy()
    close_arr = df["close"].to_numpy()

    in_position = False
    exit_target = None
    bars_in_pos = 0

    entries_arr = entries.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entries_arr[i]:
                in_position = True
                exit_target = high_ref_arr[i]
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            target_hit = (not np.isnan(exit_target)) and (close_arr[i] > exit_target)
            time_hit = bars_in_pos >= max_hold
            if target_hit or time_hit:
                exits_arr[i] = True
                in_position = False
                exit_target = None
                bars_in_pos = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits