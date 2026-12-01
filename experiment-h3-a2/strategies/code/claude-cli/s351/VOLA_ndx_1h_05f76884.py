import numpy as np
import pandas as pd

PARAM_SPACE = {
    "look_n": (10, 60, "int"),
    "pos_k": (0.05, 0.4, "float"),
    "recover": (0.4, 0.8, "float"),
    "vol_pct": (0.3, 0.8, "float"),
    "hold_max": (2, 10, "int"),
}


def indicators(df, look_n, pos_k, recover, vol_pct, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    roll_low = low.rolling(look_n, min_periods=look_n).min()
    roll_high = high.rolling(look_n, min_periods=look_n).max()
    rng = roll_high - roll_low

    low_thresh = roll_low + pos_k * rng

    bar_rng = (high - low).replace(0, np.nan)
    pos_in_bar = (close - low) / bar_rng

    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    vol_n = look_n
    atr = true_range.rolling(vol_n, min_periods=vol_n).mean()

    pct_n = max(vol_n * 3, 30)
    atr_pct_rank = atr.rolling(pct_n, min_periods=pct_n).apply(
        lambda x: pd.Series(x).rank(pct=True).iloc[-1], raw=False
    )

    out = pd.DataFrame(index=df.index)
    out["roll_low"] = roll_low
    out["roll_high"] = roll_high
    out["range"] = rng
    out["low_thresh"] = low_thresh
    out["pos_in_bar"] = pos_in_bar
    out["atr"] = atr
    out["atr_pct_rank"] = atr_pct_rank
    return out


def generate_signals(df, look_n, pos_k, recover, vol_pct, hold_max):
    ind = indicators(df, look_n, pos_k, recover, vol_pct, hold_max)

    close = df["close"]
    high = df["high"]
    low = df["low"]

    cond_weak = close < ind["low_thresh"]
    cond_recover = ind["pos_in_bar"] > recover
    cond_vol_ok = ind["atr_pct_rank"] < vol_pct

    entry_signal = (cond_weak & cond_recover & cond_vol_ok).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.to_numpy(copy=True)
    high_vals = high.to_numpy(copy=True)
    low_vals = low.to_numpy(copy=True)
    atr_vals = ind["atr"].to_numpy(copy=True)
    entry_sig_vals = entry_signal.to_numpy(copy=True)

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    entry_high = np.nan
    entry_low = np.nan
    stop_level = np.nan
    stop_k = 1.5

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            exit_now = False

            if close_vals[i] > entry_high:
                exit_now = True
            elif low_vals[i] <= stop_level:
                exit_now = True
            elif bars_held >= hold_max:
                exit_now = True

            if exit_now:
                exits_arr[i] = True
                in_position = False

        if (not in_position) and entry_sig_vals[i]:
            entries_arr[i] = True
            in_position = True
            entry_idx = i
            entry_high = high_vals[i]
            entry_low = low_vals[i]
            a = atr_vals[i]
            if np.isnan(a):
                a = 0.0
            stop_level = entry_low - stop_k * a

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits