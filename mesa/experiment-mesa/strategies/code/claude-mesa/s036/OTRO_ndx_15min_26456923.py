import numpy as np
import pandas as pd
import math

PARAM_SPACE = {
    "n_win": (8, 40, "int"),
    "thr_t": (0.4, 1.8, "float"),
    "exit_t": (-0.6, 0.6, "float"),
}


def _log_returns(df):
    close = df["close"]
    prev_close = close.shift(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.log(close / prev_close)
    r = r.replace([np.inf, -np.inf], np.nan)
    return r


def _t_stat(r, n_win):
    # Rolling, solo con información hasta la barra actual (sin center, sin shift negativo).
    m = r.rolling(window=n_win, min_periods=n_win).mean()
    s = r.rolling(window=n_win, min_periods=n_win).std(ddof=1)
    t = (m / s) * math.sqrt(n_win)
    t = t.where(s > 0, np.nan)
    return t


def indicators(df, n_win, thr_t, exit_t):
    r = _log_returns(df)
    t_stat = _t_stat(r, n_win)

    close_hour = df.index.hour
    close_minute = df.index.minute

    out = pd.DataFrame(index=df.index)
    out["log_return"] = r
    out["t_stat"] = t_stat
    out["close_hour"] = close_hour
    out["close_minute"] = close_minute
    out["thr_t_level"] = -thr_t
    out["exit_t_level"] = exit_t
    return out


def generate_signals(df, n_win, thr_t, exit_t):
    r = _log_returns(df)
    t_stat = _t_stat(r, n_win)

    idx = df.index
    n = len(idx)

    close_hour = np.asarray(idx.hour)
    close_minute = np.asarray(idx.minute)

    t_vals = t_stat.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    is_hour_22 = close_hour == 22
    is_hour_00 = close_hour == 0
    is_open_next = (close_hour == 16) & (close_minute == 30)

    position_open = False
    entry_idx = -1

    for i in range(n):
        t_i = t_vals[i]
        valid_t = not np.isnan(t_i)

        if not position_open:
            if (
                valid_t
                and is_hour_22[i]
                and (not is_hour_00[i])
                and t_i <= -thr_t
            ):
                entries[i] = True
                position_open = True
                entry_idx = i
        else:
            if i <= entry_idx:
                continue
            exit_signal_1 = valid_t and (t_i >= exit_t)
            exit_signal_2 = bool(is_open_next[i])
            if exit_signal_1 or exit_signal_2:
                if is_hour_00[i]:
                    # Regla fija: trasladar la salida a la siguiente barra operable.
                    continue
                exits[i] = True
                position_open = False
                entry_idx = -1

    entries_s = pd.Series(entries, index=idx)
    exits_s = pd.Series(exits, index=idx)
    return entries_s, exits_s