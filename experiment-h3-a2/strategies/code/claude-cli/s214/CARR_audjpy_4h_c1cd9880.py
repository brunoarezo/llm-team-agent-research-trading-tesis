import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_largo": (20, 100, "int"),
    "lookback_max": (10, 40, "int"),
    "pullback_atr": (0.3, 2.0, "float"),
    "atr_n": (7, 30, "int"),
    "hold_max": (10, 60, "int"),
}


def indicators(df, ma_largo, lookback_max, pullback_atr, atr_n, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_largo = close.rolling(window=ma_largo, min_periods=ma_largo).mean()
    ref_shift = max(1, ma_largo // 4)
    sma_largo_ref = sma_largo.shift(ref_shift)

    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    roll_max_prev = close.shift(1).rolling(window=lookback_max, min_periods=lookback_max).max()
    pullback_depth = roll_max_prev - close

    out = pd.DataFrame(index=df.index)
    out["sma_largo"] = sma_largo
    out["sma_largo_ref"] = sma_largo_ref
    out["atr"] = atr
    out["roll_max_prev"] = roll_max_prev
    out["pullback_depth"] = pullback_depth
    out["close"] = close
    return out


def generate_signals(df, ma_largo, lookback_max, pullback_atr, atr_n, hold_max):
    ind = indicators(df, ma_largo, lookback_max, pullback_atr, atr_n, hold_max)
    close = df["close"]

    close_vals = close.to_numpy(copy=True)
    sma_vals = ind["sma_largo"].to_numpy(copy=True)
    sma_ref_vals = ind["sma_largo_ref"].to_numpy(copy=True)
    atr_vals = ind["atr"].to_numpy(copy=True)
    roll_max_vals = ind["roll_max_prev"].to_numpy(copy=True)
    pullback_vals = ind["pullback_depth"].to_numpy(copy=True)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_position = 0
    target = np.nan

    for i in range(n):
        c = close_vals[i]
        s = sma_vals[i]
        s_ref = sma_ref_vals[i]
        a = atr_vals[i]
        rm = roll_max_vals[i]
        pb = pullback_vals[i]

        valid = not (
            np.isnan(c) or np.isnan(s) or np.isnan(s_ref)
            or np.isnan(a) or np.isnan(rm) or np.isnan(pb)
        )

        if in_position:
            bars_in_position += 1
            exit_signal = False
            if valid:
                if c >= target:
                    exit_signal = True
                if c < s:
                    exit_signal = True
            if bars_in_position >= hold_max:
                exit_signal = True
            if exit_signal:
                exits[i] = True
                in_position = False
                bars_in_position = 0
                target = np.nan
        else:
            if valid and i > 0 and not np.isnan(close_vals[i - 1]):
                trend_up = (c > s) and (s > s_ref)
                pullback_ok = (pb >= pullback_atr * a) and (c > s)
                resumption = c > close_vals[i - 1]
                if trend_up and pullback_ok and resumption:
                    entries[i] = True
                    in_position = True
                    bars_in_position = 0
                    target = rm

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s