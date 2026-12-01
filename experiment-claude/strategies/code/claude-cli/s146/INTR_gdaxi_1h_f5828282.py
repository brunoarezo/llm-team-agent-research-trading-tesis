import pandas as pd
import numpy as np

PARAM_SPACE = {
    "gap_k": (0.3, 3.0, "float"),
    "vol_window": (30, 150, "int"),
    "hold_bars": (1, 6, "int"),
    "session_start_hour": (7, 10, "int"),
    "session_close_hour": (16, 19, "int"),
}


def _session_bounds(df, session_start_hour, session_close_hour):
    hours = df.index.hour
    is_open_bar = hours == session_start_hour
    is_close_bar = hours == session_close_hour
    return is_open_bar, is_close_bar


def indicators(df, gap_k, vol_window, hold_bars, session_start_hour, session_close_hour):
    close = df["close"]
    is_open_bar, is_close_bar = _session_bounds(df, session_start_hour, session_close_hour)

    prev_session_close = pd.Series(np.where(is_close_bar, close, np.nan), index=df.index)
    prev_session_close = prev_session_close.ffill().shift(1)

    last_night_close = close.shift(1)

    overnight_ret = (last_night_close / prev_session_close) - 1.0
    overnight_ret = overnight_ret.where(is_open_bar)

    overnight_ret_hist = overnight_ret.ffill()
    vol_overnight = overnight_ret_hist.shift(1).rolling(vol_window, min_periods=vol_window).std()

    threshold = gap_k * vol_overnight

    out = pd.DataFrame(index=df.index)
    out["is_open_bar"] = is_open_bar
    out["is_close_bar"] = is_close_bar
    out["prev_session_close"] = prev_session_close
    out["last_night_close"] = last_night_close
    out["overnight_ret"] = overnight_ret
    out["vol_overnight"] = vol_overnight
    out["threshold"] = threshold
    out["confirm_above_prev_close"] = last_night_close > prev_session_close
    return out


def generate_signals(df, gap_k, vol_window, hold_bars, session_start_hour, session_close_hour):
    ind = indicators(df, gap_k, vol_window, hold_bars, session_start_hour, session_close_hour)

    entries = (
        ind["is_open_bar"]
        & ind["overnight_ret"].notna()
        & ind["threshold"].notna()
        & (ind["overnight_ret"] > 0)
        & (ind["overnight_ret"].abs() > ind["threshold"])
        & ind["confirm_above_prev_close"]
    ).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_positions = np.flatnonzero(entries.to_numpy())
    hours = df.index.hour
    is_close_bar_arr = ind["is_close_bar"].to_numpy()

    for pos in entry_positions:
        target = pos + hold_bars
        limit = pos
        # find session close bar position on/after entry, within same day
        j = pos
        close_cap = None
        while j < n:
            if is_close_bar_arr[j]:
                close_cap = j
                break
            # stop scanning if date changes without finding close bar (safety)
            if df.index[j].date() != df.index[pos].date():
                break
            j += 1

        if close_cap is not None:
            exit_pos = min(target, close_cap)
        else:
            exit_pos = min(target, n - 1)

        if exit_pos >= n:
            exit_pos = n - 1

        exits.iloc[exit_pos] = True

    return entries, exits