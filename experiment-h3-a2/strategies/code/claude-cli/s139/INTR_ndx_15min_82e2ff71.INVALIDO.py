import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_days": (5, 60, "int"),
    "tic_low": (0.05, 0.6, "float"),
    "exit_level": (0.7, 1.3, "float"),
    "hold_max": (4, 60, "int"),
    "close_pos_thresh": (0.15, 0.5, "float"),
}


def indicators(df, n_days, tic_low, exit_level, hold_max, close_pos_thresh):
    open_ = df["open"].astype(float)
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    close = df["close"].astype(float)
    volume = df["volume"].astype(float)

    # clave hora-del-dia como entero (evita usar objetos datetime en el buffer)
    time_key = (df.index.hour.astype("int64") * 60 + df.index.minute.astype("int64"))
    time_key = pd.Series(time_key, index=df.index)

    min_p = max(3, n_days // 3)

    def _past_median(s):
        return s.shift(1).rolling(window=n_days, min_periods=min_p).median()

    tic_median = volume.groupby(time_key).transform(_past_median)

    tic_rel = volume / tic_median
    tic_rel = tic_rel.replace([np.inf, -np.inf], np.nan)

    bar_range = (high - low)
    close_pos = (close - low) / bar_range.replace(0, np.nan)

    session_hour = df.index.hour.astype(float) + df.index.minute.astype(float) / 60.0
    in_session = ((session_hour >= 9.5) & (session_hour < 16.0)).astype(float)

    bar_return_neg = (close < open_).astype(float)

    out = pd.DataFrame(index=df.index)
    out["tic_rel"] = tic_rel
    out["tic_median"] = tic_median
    out["close_pos"] = close_pos
    out["in_session"] = in_session
    out["bar_return_neg"] = bar_return_neg
    out["bar_high"] = high
    return out


def generate_signals(df, n_days, tic_low, exit_level, hold_max, close_pos_thresh):
    ind = indicators(df, n_days, tic_low, exit_level, hold_max, close_pos_thresh)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    tic_rel = ind["tic_rel"].to_numpy()
    close_pos = ind["close_pos"].to_numpy()
    in_session = ind["in_session"].to_numpy() == 1.0
    bar_return_neg = ind["bar_return_neg"].to_numpy() == 1.0
    high = ind["bar_high"].to_numpy()

    valid = ~np.isnan(tic_rel) & ~np.isnan(close_pos)

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_high = np.nan
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            do_exit = False

            if not np.isnan(tic_rel[i]) and tic_rel[i] >= exit_level:
                do_exit = True
            if not np.isnan(high[i]) and high[i] > entry_high:
                do_exit = True
            if bars_held >= hold_max:
                do_exit = True

            if do_exit:
                exits_arr[i] = True
                in_position = False
                entry_high = np.nan
                bars_held = 0
            continue

        if (
            in_session[i]
            and valid[i]
            and tic_rel[i] < tic_low
            and bar_return_neg[i]
            and close_pos[i] < close_pos_thresh
        ):
            entries_arr[i] = True
            in_position = True
            entry_high = high[i]
            bars_held = 0

    entries.iloc[:] = entries_arr
    exits.iloc[:] = exits_arr

    return entries, exits