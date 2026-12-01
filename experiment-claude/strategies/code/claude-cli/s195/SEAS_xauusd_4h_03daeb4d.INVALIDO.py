import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback_n": (3, 30, "int"),
    "max_run": (0.03, 0.25, "float"),
    "exit_bars": (1, 6, "int"),
}


def _week_key(idx):
    iso = idx.isocalendar()
    return (iso["year"].to_numpy().astype(np.int64) * 100
            + iso["week"].to_numpy().astype(np.int64))


def _last_friday_flag(idx):
    dow = idx.dayofweek.to_numpy()
    is_fri = dow == 4
    key = _week_key(idx)
    ts = idx.asi8.astype(np.int64)
    masked_ts = np.where(is_fri, ts, np.iinfo(np.int64).min)
    helper = pd.DataFrame({"key": key, "ts": masked_ts})
    max_fri_ts = helper.groupby("key")["ts"].transform("max").to_numpy()
    is_last_fri = is_fri & (ts == max_fri_ts)
    return pd.Series(is_last_fri, index=idx)


def _reopen_flag(idx):
    dow = pd.Series(idx.dayofweek, index=idx)
    prev_dow = dow.shift(1)
    is_reopen = ((dow == 6) | (dow == 0)) & (prev_dow == 4)
    is_reopen = is_reopen.fillna(False)
    return is_reopen


def _bars_since_reopen(reopen_flag):
    session_id = reopen_flag.cumsum()
    bars_since = session_id.groupby(session_id).cumcount() + 1
    bars_since = bars_since.where(session_id > 0, 0)
    return bars_since.astype(float)


def indicators(df, lookback_n, max_run, exit_bars):
    idx = df.index
    close = df["close"]

    ret_lookback = close / close.shift(lookback_n) - 1.0

    is_last_friday = _last_friday_flag(idx).astype(float)
    is_reopen = _reopen_flag(idx).astype(float)
    bars_since_reopen = _bars_since_reopen(_reopen_flag(idx))

    exit_bars_arr = pd.Series(float(exit_bars), index=idx)

    out = pd.DataFrame(
        {
            "ret_lookback": ret_lookback,
            "is_last_friday": is_last_friday,
            "is_reopen_bar": is_reopen,
            "bars_since_reopen": bars_since_reopen,
            "exit_bars_param": exit_bars_arr,
        },
        index=idx,
    )
    return out


def generate_signals(df, lookback_n, max_run, exit_bars):
    idx = df.index
    close = df["close"]

    ret_lookback = close / close.shift(lookback_n) - 1.0
    is_last_friday = _last_friday_flag(idx)
    momentum_ok = ret_lookback < max_run

    entries = (is_last_friday & momentum_ok).fillna(False)

    reopen_flag = _reopen_flag(idx)
    bars_since_reopen = _bars_since_reopen(reopen_flag)
    exits = (bars_since_reopen == float(exit_bars)).fillna(False)

    entries = entries.reindex(idx).fillna(False).astype(bool)
    exits = exits.reindex(idx).fillna(False).astype(bool)

    return entries, exits