import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_range": (15, 70, "int"),
    "stop_frac": (0.3, 1.1, "float"),
    "giveback_R": (0.3, 1.0, "float"),
    "hold_bars": (15, 90, "int"),
}


def indicators(df, n_range, stop_frac, giveback_R, hold_bars):
    close = df["close"]
    low = df["low"]

    prev_close_max = close.shift(1).rolling(window=n_range, min_periods=n_range).max()
    prev_low_min = low.shift(1).rolling(window=n_range, min_periods=n_range).min()
    rng = prev_close_max - prev_low_min

    prev_close_max_2 = close.shift(2).rolling(window=n_range, min_periods=n_range).max()

    is_zero_bar = (df.index.hour == 0) if hasattr(df.index, "hour") else pd.Series(False, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["L"] = prev_close_max
    out["F"] = prev_low_min
    out["R"] = rng
    out["L_prev"] = prev_close_max_2
    out["is_zero_bar"] = is_zero_bar
    return out


def generate_signals(df, n_range, stop_frac, giveback_R, hold_bars):
    close = df["close"]
    n = len(df)

    ind = indicators(df, n_range, stop_frac, giveback_R, hold_bars)
    L = ind["L"].to_numpy()
    R = ind["R"].to_numpy()
    L_prev = ind["L_prev"].to_numpy()
    is_zero_bar = ind["is_zero_bar"].to_numpy()

    close_arr = close.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    entry_L = np.nan
    entry_R = np.nan
    running_max_close = -np.inf

    for t in range(n):
        if not in_position:
            if t < 1:
                continue
            if np.isnan(L[t]) or np.isnan(R[t]) or R[t] <= 0:
                continue
            if np.isnan(L_prev[t]):
                continue

            cross_now = close_arr[t] > L[t]
            cross_prev_confirmed = close_arr[t - 1] <= L_prev[t]

            if cross_now and cross_prev_confirmed:
                exec_idx = t
                exec_price_ok = True

                if is_zero_bar[t]:
                    if t + 1 < n:
                        exec_idx = t + 1
                        exec_price_ok = close_arr[exec_idx] > L[t]
                    else:
                        exec_price_ok = False

                if exec_price_ok and exec_idx < n:
                    entries[exec_idx] = True
                    in_position = True
                    entry_idx = exec_idx
                    entry_L = L[t]
                    entry_R = R[t]
                    running_max_close = close_arr[exec_idx]
        else:
            running_max_close = max(running_max_close, close_arr[t])

            invalidation = close_arr[t] <= (entry_L - stop_frac * entry_R)
            giveback = close_arr[t] <= (running_max_close - giveback_R * entry_R)
            time_exit = (t - entry_idx) >= hold_bars

            if invalidation or giveback or time_exit:
                exit_idx = t
                if is_zero_bar[t]:
                    if t + 1 < n:
                        exit_idx = t + 1
                    else:
                        exit_idx = t

                exits[exit_idx] = True
                in_position = False
                entry_idx = -1
                entry_L = np.nan
                entry_R = np.nan
                running_max_close = -np.inf

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s