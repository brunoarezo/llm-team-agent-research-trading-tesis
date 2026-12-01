import pandas as pd
import numpy as np

PARAM_SPACE = {
    "mom_window": (10, 60, "int"),
    "mom_atr": (0.5, 2.0, "float"),
    "ma_slow": (40, 120, "int"),
    "hold_max": (30, 120, "int"),
}


def indicators(df, mom_window, mom_atr, ma_slow, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()

    mom = close - close.shift(mom_window)
    mom_norm = mom / atr.replace(0, np.nan)

    sma_slow = close.rolling(ma_slow).mean()
    sma_slow_past = sma_slow.shift(mom_window)
    sma_slope = sma_slow - sma_slow_past

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["mom"] = mom
    out["mom_norm"] = mom_norm
    out["sma_slow"] = sma_slow
    out["sma_slope"] = sma_slope
    out["close"] = close
    return out


def generate_signals(df, mom_window, mom_atr, ma_slow, hold_max):
    ind = indicators(df, mom_window, mom_atr, ma_slow, hold_max)

    mom_norm = ind["mom_norm"]
    sma_slow = ind["sma_slow"]
    sma_slope = ind["sma_slope"]
    close = ind["close"]

    valid = mom_norm.notna() & sma_slow.notna() & sma_slope.notna()

    cond_mom = mom_norm > mom_atr
    cond_above = close > sma_slow
    cond_slope = sma_slope > 0

    entries_raw = (cond_mom & cond_above & cond_slope & valid).fillna(False)

    cond_exit_mom = mom_norm < 0
    close_below_sma = close < sma_slow
    prev_close_above_sma = close.shift(1) >= sma_slow.shift(1)
    cond_cross_down = close_below_sma & prev_close_above_sma

    exits_signal_raw = (cond_exit_mom | cond_cross_down).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    entries_arr = entries_raw.to_numpy()
    exits_sig_arr = exits_signal_raw.to_numpy()
    entries_out = np.zeros(n, dtype=bool)
    exits_out = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entries_arr[i]:
                entries_out[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            if exits_sig_arr[i] or bars_held >= hold_max:
                exits_out[i] = True
                in_position = False
                bars_held = 0

    entries = pd.Series(entries_out, index=df.index)
    exits = pd.Series(exits_out, index=df.index)

    return entries, exits