import numpy as np
import pandas as pd

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "k": (0.5, 4.0, "float"),
    "min_hold_bars": (1, 6, "int"),
}


def _session_id(index):
    return pd.Series(index.date, index=index)


def indicators(df, atr_n, k, min_hold_bars):
    sess = _session_id(df.index)

    daily_close = df["close"].groupby(sess).last()
    daily_high = df["high"].groupby(sess).max()
    daily_low = df["low"].groupby(sess).min()

    daily_prev_close = daily_close.shift(1)
    tr = pd.concat(
        [
            daily_high - daily_low,
            (daily_high - daily_prev_close).abs(),
            (daily_low - daily_prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    daily_atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    daily_ret = daily_close - daily_prev_close

    session_last_bar = ~sess.duplicated(keep="last")
    session_last_bar = session_last_bar.reindex(df.index).fillna(False)

    prev_daily_ret = daily_ret.shift(1)
    prev_daily_atr = daily_atr.shift(1)

    prev_ret_map = sess.map(prev_daily_ret)
    prev_atr_map = sess.map(prev_daily_atr)

    threshold = -k * prev_atr_map

    session_min_so_far = df["low"].groupby(sess).cummin()

    out = pd.DataFrame(index=df.index)
    out["session_last_bar"] = session_last_bar.astype(float)
    out["prev_day_ret"] = prev_ret_map.values
    out["prev_day_atr"] = prev_atr_map.values
    out["ret_threshold"] = threshold.values
    out["close_above_session_min"] = (df["close"] > session_min_so_far).astype(float)
    out["bars_since_entry_eligible"] = float(min_hold_bars)
    return out


def generate_signals(df, atr_n, k, min_hold_bars):
    ind = indicators(df, atr_n, k, min_hold_bars)

    session_last_bar = ind["session_last_bar"].astype(bool)
    prev_day_ret = ind["prev_day_ret"]
    ret_threshold = ind["ret_threshold"]
    close_above_min = ind["close_above_session_min"].astype(bool)

    not_extreme_drop = prev_day_ret > ret_threshold
    not_extreme_drop = not_extreme_drop.fillna(False)

    entries = session_last_bar & not_extreme_drop & close_above_min

    sess = _session_id(df.index)
    is_first_bar_of_session = ~sess.duplicated(keep="first")
    is_first_bar_of_session = pd.Series(is_first_bar_of_session, index=df.index)

    n = len(df)
    entries_arr = entries.to_numpy()
    first_bar_arr = is_first_bar_of_session.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    hold = int(min_hold_bars)
    i = 0
    while i < n:
        if entries_arr[i]:
            bars_of_new_session_seen = 0
            j = i + 1
            exit_idx = None
            while j < n:
                if first_bar_arr[j]:
                    bars_of_new_session_seen += 1
                if bars_of_new_session_seen >= hold and first_bar_arr[j]:
                    exit_idx = j
                    break
                j += 1
            if exit_idx is not None:
                exits_arr[exit_idx] = True
        i += 1

    exits = pd.Series(exits_arr, index=df.index)

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits