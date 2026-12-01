import numpy as np
import pandas as pd
import math

PARAM_SPACE = {
    "n_mom": (3, 40, "int"),
    "tp_atr": (1.0, 4.0, "float"),
    "sl_atr": (0.5, 3.0, "float"),
    "hold_max": (6, 50, "int"),
}


def _atr14(df):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=14, min_periods=14).mean()
    return atr


def indicators(df, n_mom, tp_atr, sl_atr, hold_max):
    close = df["close"]
    atr = _atr14(df)
    momentum = close - close.shift(n_mom)

    out = pd.DataFrame(index=df.index)
    out["atr14"] = atr
    out["momentum"] = momentum
    out["close_ref"] = close.shift(n_mom)
    out["tp_distance"] = tp_atr * atr
    out["sl_distance"] = sl_atr * atr
    return out


def generate_signals(df, n_mom, tp_atr, sl_atr, hold_max):
    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    if n == 0:
        return (
            pd.Series(entries, index=df.index),
            pd.Series(exits, index=df.index),
        )

    close = df["close"].to_numpy()
    high = df["high"].to_numpy()
    low = df["low"].to_numpy()
    open_ = df["open"].to_numpy()
    atr = _atr14(df).to_numpy()

    # Hour-of-day of each bar, used to avoid executing on the broker's 00:00 bar.
    try:
        hours = df.index.hour.to_numpy()
    except AttributeError:
        hours = np.zeros(n, dtype=int)

    in_pos = False
    armed_entry_bar = -1
    entry_bar_idx = -1
    p0 = 0.0
    atr0 = 0.0
    target = 0.0
    stop = 0.0

    for i in range(n):
        # --- manage an open position ---
        if in_pos:
            bars_since_entry = i - entry_bar_idx
            if bars_since_entry >= 1:
                if hours[i] != 0:
                    stop_hit = low[i] <= stop
                    target_hit = high[i] >= target
                    if stop_hit:
                        exits[i] = True
                        in_pos = False
                    elif target_hit:
                        exits[i] = True
                        in_pos = False

                if in_pos and bars_since_entry >= hold_max and hours[i] != 0:
                    exits[i] = True
                    in_pos = False
                # if hours[i] == 0, any time-exit decision is deferred to the
                # next (04:00) bar automatically, since in_pos stays True.

        # --- look for / execute a new entry while flat ---
        if not in_pos:
            if armed_entry_bar == -1:
                if i >= n_mom and not np.isnan(atr[i]) and close[i] > close[i - n_mom]:
                    desired = i + 1
                    if desired < n and hours[desired] == 0:
                        desired += 1
                    if desired < n:
                        armed_entry_bar = desired
            elif i == armed_entry_bar:
                entries[i] = True
                in_pos = True
                entry_bar_idx = i
                p0 = open_[i]
                ref_atr_idx = i - 1 if i - 1 >= 0 else i
                atr0 = atr[ref_atr_idx]
                if np.isnan(atr0):
                    atr0 = 0.0
                target = p0 + tp_atr * atr0
                stop = p0 - sl_atr * atr0
                armed_entry_bar = -1

    return (
        pd.Series(entries, index=df.index),
        pd.Series(exits, index=df.index),
    )