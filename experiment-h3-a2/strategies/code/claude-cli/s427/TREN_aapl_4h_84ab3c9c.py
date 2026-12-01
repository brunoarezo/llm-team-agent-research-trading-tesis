import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ema_fast": (5, 40, "int"),
    "ema_slow": (30, 150, "int"),
    "breakout_len": (5, 40, "int"),
    "atr_mult": (1.0, 6.0, "float"),
}


def indicators(df, ema_fast, ema_slow, breakout_len, atr_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    ema_fast_s = close.ewm(span=ema_fast, adjust=False).mean()
    ema_slow_s = close.ewm(span=ema_slow, adjust=False).mean()

    rolling_max_close = close.rolling(window=breakout_len, min_periods=breakout_len).max()

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr24 = tr.rolling(window=24, min_periods=24).mean()

    out = pd.DataFrame(index=df.index)
    out["ema_fast"] = ema_fast_s
    out["ema_slow"] = ema_slow_s
    out["rolling_max_close"] = rolling_max_close
    out["atr24"] = atr24
    out["atr_trail_level"] = rolling_max_close - atr_mult * atr24
    return out


def generate_signals(df, ema_fast, ema_slow, breakout_len, atr_mult):
    close = df["close"]
    ind = indicators(df, ema_fast, ema_slow, breakout_len, atr_mult)

    ema_fast_s = ind["ema_fast"]
    ema_slow_s = ind["ema_slow"]
    rolling_max_close = ind["rolling_max_close"]
    atr24 = ind["atr24"]

    cond_trend = ema_fast_s > ema_slow_s
    cond_above_slow = close > ema_slow_s
    cond_breakout = close >= rolling_max_close

    entries = cond_trend & cond_above_slow & cond_breakout
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    peak_close = np.nan

    close_vals = close.values
    ema_fast_vals = ema_fast_s.values
    atr_vals = atr24.values
    entries_vals = entries.values
    exits_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            if close_vals[i] > peak_close or np.isnan(peak_close):
                peak_close = close_vals[i]

            atr_ok = not np.isnan(atr_vals[i])
            trail_level = peak_close - atr_mult * atr_vals[i] if atr_ok else -np.inf

            cond_exit_ema = close_vals[i] < ema_fast_vals[i]
            cond_exit_trail = atr_ok and (close_vals[i] < trail_level)

            if cond_exit_ema or cond_exit_trail:
                exits_vals[i] = True
                in_position = False
                peak_close = np.nan
        else:
            if entries_vals[i]:
                in_position = True
                peak_close = close_vals[i]

    exits = pd.Series(exits_vals, index=df.index)
    return entries, exits