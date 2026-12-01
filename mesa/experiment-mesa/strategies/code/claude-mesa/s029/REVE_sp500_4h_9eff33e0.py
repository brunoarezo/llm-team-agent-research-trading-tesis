import pandas as pd
import numpy as np

PARAM_SPACE = {
    "w": (5, 30, "int"),
    "c": (1.0, 3.5, "float"),
    "h": (4, 20, "int"),
}


def _broker_hour(index):
    return index.hour


def _atr(df, period):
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


def indicators(df, w, c, h):
    close = df["close"]

    atr50 = _atr(df, 50)

    rolling_min = close.rolling(window=w, min_periods=w).min()
    rolling_max = close.rolling(window=w, min_periods=w).max()
    is_window_min = close <= rolling_min

    drop_ratio = (rolling_max - close) / atr50

    allowed_hours = _broker_hour(df.index)
    is_tradable_hour = pd.Series(
        np.isin(allowed_hours, [4, 8, 12, 16, 20]), index=df.index
    )

    out = pd.DataFrame(index=df.index)
    out["atr50"] = atr50
    out["rolling_min"] = rolling_min
    out["rolling_max"] = rolling_max
    out["drop_ratio"] = drop_ratio
    out["is_window_min"] = is_window_min.astype(float)
    out["is_tradable_hour"] = is_tradable_hour.astype(float)
    return out


def generate_signals(df, w, c, h):
    close = df["close"]
    n = len(df)

    atr50 = _atr(df, 50)
    rolling_min = close.rolling(window=w, min_periods=w).min()
    rolling_max = close.rolling(window=w, min_periods=w).max()
    is_window_min = close <= rolling_min
    drop_ratio = (rolling_max - close) / atr50

    allowed_hours = _broker_hour(df.index)
    is_tradable_hour = np.isin(allowed_hours, [4, 8, 12, 16, 20])

    valid_data = atr50.notna() & rolling_min.notna() & rolling_max.notna()

    entry_cond = (
        is_tradable_hour
        & is_window_min.to_numpy()
        & (drop_ratio.to_numpy() <= c)
        & valid_data.to_numpy()
    )

    close_arr = close.to_numpy()
    atr_arr = atr50.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    entry_atr = np.nan
    pending_exit = False  # exit postponed from a 00:00 bar

    for t in range(n):
        if pending_exit:
            exits[t] = True
            in_position = False
            pending_exit = False
            entry_idx = -1
            entry_price = np.nan
            entry_atr = np.nan
            continue

        if in_position:
            bars_held = t - entry_idx
            stop_hit = False
            if np.isfinite(entry_atr) and np.isfinite(close_arr[t]):
                stop_level = entry_price - 2.5 * entry_atr
                if close_arr[t] < stop_level:
                    stop_hit = True

            time_exit_due = bars_held >= h

            should_close = False
            if stop_hit:
                should_close = True
            elif bars_held >= 6 and time_exit_due:
                should_close = True

            if should_close:
                if not is_tradable_hour[t]:
                    pending_exit = True
                else:
                    exits[t] = True
                    in_position = False
                    entry_idx = -1
                    entry_price = np.nan
                    entry_atr = np.nan
                continue

        if (not in_position) and entry_cond[t]:
            entries[t] = True
            in_position = True
            entry_idx = t
            entry_price = close_arr[t]
            entry_atr = atr_arr[t]

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s