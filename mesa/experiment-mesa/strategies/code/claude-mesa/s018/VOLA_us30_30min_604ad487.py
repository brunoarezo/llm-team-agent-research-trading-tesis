import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_lo": (0.7, 1.2, "float"),
    "k_hi": (1.2, 2.2, "float"),
    "hold_max": (8, 32, "int"),
    "stop_atr": (1.0, 4.0, "float"),
}


def indicators(df, k_lo, k_hi, hold_max, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    log_ret = np.log(close / close.shift(1))
    sq_ret = log_ret ** 2

    short_var = sq_ret.rolling(48, min_periods=48).mean()
    long_var = sq_ret.rolling(480, min_periods=480).mean()
    ratio = short_var / long_var

    storm = (ratio >= k_hi)
    storm_recent = storm.rolling(192, min_periods=1).max().fillna(0).astype(bool)

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr48 = tr.rolling(48, min_periods=48).mean()

    broker_hour = df.index.hour
    hour_ok = pd.Series(
        (broker_hour >= 13) & (broker_hour <= 23),
        index=df.index,
    )
    is_midnight = pd.Series(broker_hour == 0, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["ratio"] = ratio
    out["storm_recent"] = storm_recent.astype(float)
    out["atr48"] = atr48
    out["hour_ok"] = hour_ok.astype(float)
    out["is_midnight"] = is_midnight.astype(float)
    return out


def generate_signals(df, k_lo, k_hi, hold_max, stop_atr):
    close = df["close"]
    n = len(df)

    ind = indicators(df, k_lo, k_hi, hold_max, stop_atr)
    ratio = ind["ratio"]
    storm_recent = ind["storm_recent"].astype(bool)
    atr48 = ind["atr48"]
    hour_ok = ind["hour_ok"].astype(bool)
    is_midnight = ind["is_midnight"].astype(bool)

    ratio_prev = ratio.shift(1)
    cross_down = (ratio_prev >= k_lo) & (ratio < k_lo)

    trigger = cross_down & storm_recent & (~is_midnight)
    trigger_vals = trigger.to_numpy()
    hour_ok_vals = hour_ok.to_numpy()
    is_mid_vals = is_midnight.to_numpy()
    close_vals = close.to_numpy()
    atr_vals = atr48.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    last_entry_idx = -10_000
    refractory = 96
    max_wait = 48
    hold_max_i = int(hold_max)
    stop_atr_f = float(stop_atr)

    # Pending signal awaiting a valid broker hour window
    pending_trigger_idx = -1  # index when the signal was generated (for expiry and ATR source)

    i = 0
    while i < n:
        # Check expiry of pending signal
        if pending_trigger_idx != -1:
            if i - pending_trigger_idx > max_wait:
                pending_trigger_idx = -1

        # New trigger fires, regardless of pending state (refractory already filters density)
        if trigger_vals[i] and (i - last_entry_idx) > refractory:
            if hour_ok_vals[i]:
                # Immediate entry
                entries[i] = True
                last_entry_idx = i
                entry_atr = atr_vals[i]
                entry_price = close_vals[i]
                exit_idx = min(i + hold_max_i, n - 1)
                # avoid exiting on midnight bar
                if is_mid_vals[exit_idx] and exit_idx + 1 < n:
                    exit_idx += 1
                elif is_mid_vals[exit_idx] and exit_idx + 1 >= n:
                    exit_idx = exit_idx  # last bar fallback

                stop_level = entry_price - stop_atr_f * entry_atr if not np.isnan(entry_atr) else -np.inf
                stop_hit_idx = -1
                for j in range(i + 1, min(i + hold_max_i, n - 1) + 1):
                    if close_vals[j] < stop_level:
                        stop_hit_idx = j
                        break
                final_exit_idx = exit_idx
                if stop_hit_idx != -1 and stop_hit_idx < exit_idx:
                    final_exit_idx = stop_hit_idx
                    if is_mid_vals[final_exit_idx] and final_exit_idx + 1 < n:
                        final_exit_idx += 1
                exits[final_exit_idx] = True
                pending_trigger_idx = -1
            else:
                pending_trigger_idx = i
        elif pending_trigger_idx != -1 and hour_ok_vals[i] and not is_mid_vals[i]:
            if (i - last_entry_idx) > refractory:
                entries[i] = True
                last_entry_idx = i
                entry_atr = atr_vals[pending_trigger_idx]
                if np.isnan(entry_atr):
                    entry_atr = atr_vals[i]
                entry_price = close_vals[i]
                exit_idx = min(i + hold_max_i, n - 1)
                if is_mid_vals[exit_idx] and exit_idx + 1 < n:
                    exit_idx += 1

                stop_level = entry_price - stop_atr_f * entry_atr if not np.isnan(entry_atr) else -np.inf
                stop_hit_idx = -1
                for j in range(i + 1, min(i + hold_max_i, n - 1) + 1):
                    if close_vals[j] < stop_level:
                        stop_hit_idx = j
                        break
                final_exit_idx = exit_idx
                if stop_hit_idx != -1 and stop_hit_idx < exit_idx:
                    final_exit_idx = stop_hit_idx
                    if is_mid_vals[final_exit_idx] and final_exit_idx + 1 < n:
                        final_exit_idx += 1
                exits[final_exit_idx] = True
            pending_trigger_idx = -1
        i += 1

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s