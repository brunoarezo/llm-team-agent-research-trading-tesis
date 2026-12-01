import pandas as pd
import numpy as np

PARAM_SPACE = {
    "breakout_n": (10, 70, "int"),
    "vol_pct": (30, 80, "float"),
    "trend_ma": (50, 350, "int"),
    "atr_trail": (1.5, 6.0, "float"),
    "exit_ma": (20, 100, "int"),
}


def indicators(df, breakout_n, vol_pct, trend_ma, atr_trail, exit_ma):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean()

    rolling_high = close.shift(1).rolling(window=int(breakout_n), min_periods=int(breakout_n)).max()
    is_breakout = close >= rolling_high

    atr_rank_pct = atr.rolling(window=250, min_periods=50).apply(
        lambda s: (s <= s.iloc[-1]).mean() * 100.0, raw=False
    )

    trend_ma_series = close.rolling(window=int(trend_ma), min_periods=int(trend_ma)).mean()
    exit_ma_series = close.rolling(window=int(exit_ma), min_periods=int(exit_ma)).mean()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["rolling_high"] = rolling_high
    out["is_breakout"] = is_breakout.astype(float)
    out["atr_rank_pct"] = atr_rank_pct
    out["trend_ma"] = trend_ma_series
    out["exit_ma"] = exit_ma_series
    out["vol_pct_threshold"] = float(vol_pct)
    return out


def generate_signals(df, breakout_n, vol_pct, trend_ma, atr_trail, exit_ma):
    close = df["close"]
    ind = indicators(df, breakout_n, vol_pct, trend_ma, atr_trail, exit_ma)

    regime_ok = ind["atr_rank_pct"] > float(vol_pct)
    trend_ok = close > ind["trend_ma"]
    breakout = ind["is_breakout"] > 0

    long_condition = breakout & regime_ok & trend_ok
    long_condition = long_condition.fillna(False)

    exit_ma_exit = close < ind["exit_ma"]
    exit_ma_exit = exit_ma_exit.fillna(False)

    atr = ind["atr"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    max_close_since_entry = np.nan

    close_vals = close.values
    atr_vals = atr.values
    long_vals = long_condition.values
    exit_ma_vals = exit_ma_exit.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        c = close_vals[i]
        a = atr_vals[i]

        if in_position:
            if not np.isnan(c):
                if np.isnan(max_close_since_entry) or c > max_close_since_entry:
                    max_close_since_entry = c

            trail_stop_hit = False
            if not np.isnan(a) and not np.isnan(max_close_since_entry):
                trail_level = max_close_since_entry - float(atr_trail) * a
                if c < trail_level:
                    trail_stop_hit = True

            ma_exit_hit = bool(exit_ma_vals[i])

            if trail_stop_hit or ma_exit_hit:
                exits_arr[i] = True
                in_position = False
                max_close_since_entry = np.nan
        else:
            if bool(long_vals[i]) and not np.isnan(c):
                entries_arr[i] = True
                in_position = True
                max_close_since_entry = c

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits