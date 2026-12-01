import pandas as pd
import numpy as np

PARAM_SPACE = {
    "mom_bars": (6, 30, "int"),
    "vol_bars": (20, 50, "int"),
    "z_entry": (0.5, 1.5, "float"),
    "ma_bars": (30, 120, "int"),
    "stop_atr": (2.0, 4.0, "float"),
}


def indicators(df, mom_bars, vol_bars, z_entry, ma_bars, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ret1 = close.pct_change()
    vol = ret1.rolling(vol_bars).std()

    mom_ret = close.pct_change(mom_bars)
    norm_mom = mom_ret / vol

    ema = close.ewm(span=ma_bars, adjust=False).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(vol_bars).mean()

    out = pd.DataFrame(index=df.index)
    out["norm_mom"] = norm_mom
    out["ema"] = ema
    out["atr"] = atr
    out["close"] = close
    return out


def generate_signals(df, mom_bars, vol_bars, z_entry, ma_bars, stop_atr):
    ind = indicators(df, mom_bars, vol_bars, z_entry, ma_bars, stop_atr)
    close = df["close"]

    norm_mom = ind["norm_mom"]
    ema = ind["ema"]
    atr = ind["atr"]

    valid = norm_mom.notna() & ema.notna() & atr.notna()

    entries = (norm_mom > z_entry) & (close > ema) & valid
    entries = entries.fillna(False)

    exit_signal_cond = ((norm_mom < 0) | (close < ema)) & valid
    exit_signal_cond = exit_signal_cond.fillna(False)

    n = len(df)
    entries_arr = entries.to_numpy(copy=True)
    exit_cond_arr = exit_signal_cond.to_numpy(copy=True)
    close_arr = close.to_numpy(copy=True)
    atr_arr = atr.to_numpy(copy=True)

    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    running_max = -np.inf

    for i in range(n):
        if in_position:
            if close_arr[i] > running_max:
                running_max = close_arr[i]

            stop_level = running_max - stop_atr * atr_arr[i] if not np.isnan(atr_arr[i]) else -np.inf
            hit_stop = close_arr[i] < stop_level

            if exit_cond_arr[i] or hit_stop:
                exits_arr[i] = True
                in_position = False
                running_max = -np.inf
                continue

        if (not in_position) and entries_arr[i]:
            in_position = True
            running_max = close_arr[i]
            # avoid re-entering on the same bar it just exited; entry already consumed
        else:
            # if we just entered, prevent entries flag causing duplicate issues downstream
            pass

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits