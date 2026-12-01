import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_ma": (50, 300, "int"),
    "ret_n": (2, 20, "int"),
    "caida_max": (0.005, 0.05, "float"),
    "hold_bars": (2, 12, "int"),
}


def indicators(df, n_ma, ret_n, caida_max, hold_bars):
    close = df["close"]
    sma = close.rolling(n_ma, min_periods=n_ma).mean()
    ret = close.pct_change(ret_n)

    hour = df.index.hour
    weekday = df.index.dayofweek

    in_tokyo_window = ((hour == 23) | (hour == 0) | (hour == 1)).astype(int)
    is_weekday = (weekday < 5).astype(int)

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["ret_n"] = ret
    out["in_tokyo_window"] = in_tokyo_window
    out["is_weekday"] = is_weekday
    out["above_sma_prev"] = (close.shift(1) > sma.shift(1)).astype(float)
    out["caida_ok"] = (ret.shift(1) > -caida_max).astype(float)
    return out


def generate_signals(df, n_ma, ret_n, caida_max, hold_bars):
    close = df["close"]
    sma = close.rolling(n_ma, min_periods=n_ma).mean()
    ret = close.pct_change(ret_n)

    hour = df.index.hour
    weekday = df.index.dayofweek

    in_tokyo_window = (hour == 23) | (hour == 0) | (hour == 1)
    is_weekday = weekday < 5

    prev_close = close.shift(1)
    prev_sma = sma.shift(1)
    prev_ret = ret.shift(1)

    regime_ok = prev_close > prev_sma
    no_crash = prev_ret > -caida_max

    entries = in_tokyo_window & is_weekday & regime_ok & no_crash
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_below_sma = (close < sma).fillna(False).to_numpy()

    last_exit_covered = -1
    for idx in entry_idx:
        if idx <= last_exit_covered:
            continue
        time_exit = min(idx + hold_bars, n - 1)
        exit_pos = time_exit
        for j in range(idx + 1, time_exit + 1):
            if close_below_sma[j]:
                exit_pos = j
                break
        exits.iloc[exit_pos] = True
        last_exit_covered = exit_pos

    return entries, exits