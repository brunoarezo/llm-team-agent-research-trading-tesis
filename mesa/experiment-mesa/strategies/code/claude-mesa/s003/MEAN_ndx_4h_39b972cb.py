import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_low": (8, 24, "int"),
    "hold_max": (10, 34, "int"),
    "sl_atr": (1.5, 3.5, "float"),
}


def _atr(df, period=14):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=period, min_periods=period).mean()
    return atr


def indicators(df, n_low, hold_max, sl_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    rolling_min_close = close.rolling(window=n_low, min_periods=n_low).min()
    rolling_max_high = high.rolling(window=n_low, min_periods=n_low).max()
    rolling_min_low = low.rolling(window=n_low, min_periods=n_low).min()
    mid_channel = (rolling_max_high + rolling_min_low) / 2.0
    atr14 = _atr(df, 14)

    is_lowest_close = (close == rolling_min_close)

    out = pd.DataFrame(index=df.index)
    out["rolling_min_close"] = rolling_min_close
    out["rolling_max_high"] = rolling_max_high
    out["rolling_min_low"] = rolling_min_low
    out["mid_channel"] = mid_channel
    out["atr14"] = atr14
    out["is_lowest_close"] = is_lowest_close.astype(float)
    return out


def generate_signals(df, n_low, hold_max, sl_atr):
    ind = indicators(df, n_low, hold_max, sl_atr)

    close = df["close"]
    high = df["high"]
    low = df["low"]

    is_lowest_close = ind["is_lowest_close"].fillna(0).astype(bool)
    mid_channel = ind["mid_channel"]
    atr14 = ind["atr14"]

    is_hour0 = pd.Series(df.index).dt.hour.eq(0).to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.to_numpy()
    high_vals = high.to_numpy()
    low_vals = low.to_numpy()
    is_lowest_vals = is_lowest_close.to_numpy()
    mid_vals = mid_channel.to_numpy()
    atr_vals = atr14.to_numpy()

    in_position = False
    entry_idx = -1
    p0 = np.nan
    target = np.nan
    stop_level = np.nan
    bars_held = 0

    i = 0
    while i < n:
        if not in_position:
            # signal evaluated on bar t = i-1 (closed bar), executed at open of bar i
            # but we must skip entries that would land on a 00:00 bar -> shift to next
            # Find a pending signal: look at previous bar (i-1) for the lowest-close condition
            if i >= 1 and is_lowest_vals[i - 1]:
                t = i - 1
                if not (np.isnan(mid_vals[t]) or np.isnan(atr_vals[t])):
                    exec_idx = i
                    if is_hour0[exec_idx]:
                        exec_idx = exec_idx + 1 if exec_idx + 1 < n else None
                    if exec_idx is not None and exec_idx < n:
                        entries[exec_idx] = True
                        in_position = True
                        entry_idx = exec_idx
                        p0 = close_vals[exec_idx] if False else None
                        # p0 is the execution price; approximate with open at exec bar
                        p0 = df["open"].to_numpy()[exec_idx]
                        target = mid_vals[t]
                        stop_level = p0 - sl_atr * atr_vals[t]
                        bars_held = 0
                        i = exec_idx
            i += 1
            continue
        else:
            # we are in position, evaluate bar i as a potential exit bar
            if is_hour0[i]:
                # cannot execute exit here, carry over to next 04:00 bar
                i += 1
                continue

            bars_held += 1
            hit_stop = low_vals[i] <= stop_level
            hit_target = high_vals[i] >= target
            time_exit = bars_held >= hold_max

            if hit_stop or hit_target or time_exit:
                exits[i] = True
                in_position = False
                entry_idx = -1
                p0 = np.nan
                target = np.nan
                stop_level = np.nan
                bars_held = 0
            i += 1
            continue

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s