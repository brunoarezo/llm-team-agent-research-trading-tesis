import pandas as pd
import numpy as np

PARAM_SPACE = {
    "look": (10, 40, "int"),
    "drop_min": (1.5, 4.5, "float"),
    "hold": (3, 8, "int"),
    "stop_atr": (1.0, 3.0, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr


def _atr(df, n=14):
    tr = _true_range(df)
    return tr.ewm(alpha=1.0 / n, min_periods=n, adjust=False).mean()


def indicators(df, look, drop_min, hold, stop_atr):
    close = df["close"]
    atr14 = _atr(df, 14)

    rolling_min_close = close.rolling(window=look, min_periods=look).min()
    is_new_min = close <= rolling_min_close

    rolling_max_7 = close.rolling(window=7, min_periods=7).max()
    drop = (rolling_max_7 - close) / atr14.replace(0, np.nan)

    sma10 = close.rolling(window=10, min_periods=10).mean()

    hour = df.index.hour
    is_exec_hour = hour.isin([12, 16, 20])
    is_midnight = hour == 0

    out = pd.DataFrame(index=df.index)
    out["atr14"] = atr14
    out["rolling_min_close"] = rolling_min_close
    out["is_new_min"] = is_new_min.astype(float)
    out["drop"] = drop
    out["sma10"] = sma10
    out["is_exec_hour"] = is_exec_hour.astype(float)
    out["is_midnight"] = is_midnight.astype(float)
    return out


def generate_signals(df, look, drop_min, hold, stop_atr):
    n = len(df)
    close = df["close"].values
    open_ = df["open"].values

    ind = indicators(df, look, drop_min, hold, stop_atr)
    atr14 = ind["atr14"].values
    is_new_min = ind["is_new_min"].values.astype(bool)
    drop = ind["drop"].values
    sma10 = ind["sma10"].values
    is_exec_hour = ind["is_exec_hour"].values.astype(bool)
    is_midnight = ind["is_midnight"].values.astype(bool)

    valid_signal = is_new_min & (drop >= drop_min) & ~np.isnan(drop) & ~np.isnan(atr14)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    entry_atr = np.nan
    pending_signal_idx = -1  # index t where signal fired, waiting for execution bar

    max_wait = 2

    for t in range(n):
        # Manage pending entry: look for first bar after signal with exec hour within max_wait
        if not in_position and pending_signal_idx != -1:
            wait_elapsed = t - pending_signal_idx
            if wait_elapsed > max_wait:
                # waited too long without finding an exec-hour bar; discard
                pending_signal_idx = -1
            elif is_exec_hour[t]:
                # execute entry at the OPEN of this bar
                entries[t] = True
                in_position = True
                entry_idx = t
                entry_price = open_[t]
                entry_atr = atr14[t - 1] if t > 0 and not np.isnan(atr14[t - 1]) else atr14[t]
                pending_signal_idx = -1
            elif is_midnight[t] and wait_elapsed >= 1:
                # if waiting would require going through midnight bar beyond allowed wait, discard
                # (midnight bar itself is never an exec bar; just continue waiting unless exceeds max_wait)
                pass

        if not in_position and pending_signal_idx == -1 and valid_signal[t]:
            # freeze entry ATR candidate will be set at actual entry bar (prior bar's ATR)
            pending_signal_idx = t

        if in_position:
            bars_held = t - entry_idx
            if t > entry_idx:
                target_hit = close[t] >= sma10[t] if not np.isnan(sma10[t]) else False
                stop_hit = close[t] < (entry_price - stop_atr * entry_atr) if not np.isnan(entry_atr) else False
                time_hit = bars_held >= hold

                if target_hit or stop_hit or time_hit:
                    exec_t = t + 1
                    if exec_t < n:
                        if is_midnight[exec_t] and exec_t + 1 < n:
                            exec_t = exec_t + 1
                        if exec_t < n:
                            exits[exec_t] = True
                            in_position = False
                            entry_idx = -1
                            entry_price = np.nan
                            entry_atr = np.nan

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s