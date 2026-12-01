import pandas as pd
import numpy as np

PARAM_SPACE = {
    "fix_hour": (14, 18, "int"),
    "entry_bars": (1, 6, "int"),
    "session_lookback": (4, 20, "int"),
    "hold_max": (1, 8, "int"),
    "weekday_mode": (0, 2, "int"),
}


def _weekday_mask(idx, weekday_mode):
    wd = idx.weekday
    if weekday_mode == 0:
        allowed = (1, 2, 3)
    elif weekday_mode == 1:
        allowed = (0, 1, 2, 3)
    else:
        allowed = (1, 2, 3, 4)
    return pd.Series(np.isin(wd, allowed), index=idx)


def indicators(df, fix_hour, entry_bars, session_lookback, hold_max, weekday_mode):
    idx = df.index
    hours = idx.hour
    minutes = idx.minute

    entry_hour = idx.hour + (idx.minute >= 30) * 0
    is_entry_bar = pd.Series(False, index=idx)
    fix_time_minutes = fix_hour * 60
    bar_minutes = idx.hour * 60 + idx.minute
    entry_target_minutes = fix_time_minutes - entry_bars * 30
    is_entry_bar = pd.Series(bar_minutes.values == (entry_target_minutes % 1440), index=idx)

    is_fix_bar = pd.Series(bar_minutes.values == (fix_time_minutes % 1440), index=idx)

    session_start_minutes = fix_time_minutes - session_lookback * 30
    close = df["close"]

    session_ret = pd.Series(np.nan, index=idx)
    day_key = idx.normalize()
    df_tmp = pd.DataFrame({
        "close": close.values,
        "bar_min": bar_minutes.values,
        "day": day_key,
    }, index=idx)

    session_open_close = pd.Series(np.nan, index=idx)
    for day, g in df_tmp.groupby("day"):
        mask_session_start = g["bar_min"] >= (session_start_minutes % 1440)
        mask_session_end = g["bar_min"] <= (fix_time_minutes % 1440)
        session_mask = mask_session_start & mask_session_end
        g_session = g[session_mask]
        if len(g_session) == 0:
            continue
        first_close = g_session["close"].iloc[0]
        session_open_close.loc[g_session.index] = first_close

    ret_since_session_open = (close - session_open_close) / session_open_close

    weekday_ok = _weekday_mask(idx, weekday_mode)

    out = pd.DataFrame(index=idx)
    out["bar_minutes"] = bar_minutes.values
    out["is_entry_bar"] = is_entry_bar.values
    out["is_fix_bar"] = is_fix_bar.values
    out["ret_since_session_open"] = ret_since_session_open.values
    out["weekday_ok"] = weekday_ok.values
    return out


def generate_signals(df, fix_hour, entry_bars, session_lookback, hold_max, weekday_mode):
    ind = indicators(df, fix_hour, entry_bars, session_lookback, hold_max, weekday_mode)

    entries = (
        ind["is_entry_bar"]
        & ind["weekday_ok"]
        & (ind["ret_since_session_open"] < 0)
    ).fillna(False)

    exits_fix = ind["is_fix_bar"].fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    entry_positions = np.flatnonzero(entries.values)
    exit_fix_positions = np.flatnonzero(exits_fix.values)

    for pos in entry_positions:
        max_hold_pos = min(pos + hold_max, n - 1)
        candidate_exits = exit_fix_positions[
            (exit_fix_positions > pos) & (exit_fix_positions <= max_hold_pos)
        ]
        if len(candidate_exits) > 0:
            exit_pos = candidate_exits[0]
        else:
            exit_pos = max_hold_pos
        exits.iloc[exit_pos] = True

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits