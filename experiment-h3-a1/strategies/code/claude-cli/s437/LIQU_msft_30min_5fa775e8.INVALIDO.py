import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "close_pos_pct": (0.05, 0.35, "float"),
    "day_ret_thresh": (-0.015, -0.002, "float"),
    "hold_bars": (1, 8, "int"),
    "vol_lookback": (10, 80, "int"),
}


def _session_keys(df):
    return df.index.normalize()


def indicators(df, close_pos_pct, day_ret_thresh, hold_bars, vol_lookback):
    session = _session_keys(df)

    day_open = df.groupby(session)["open"].transform("first")
    day_high_running = df.groupby(session)["high"].cummax()
    day_low_running = df.groupby(session)["low"].cummin()

    rng = (day_high_running - day_low_running).replace(0, np.nan)
    pos_in_range = (df["close"] - day_low_running) / rng

    day_ret = df["close"] / day_open - 1.0

    is_last_bar = session != session.to_series(index=df.index).shift(-1).values
    is_last_bar = pd.Series(is_last_bar, index=df.index)

    day_close = df.groupby(session)["close"].transform("last")
    day_high_final = df.groupby(session)["high"].transform("max")
    day_low_final = df.groupby(session)["low"].transform("max") * 0 + df.groupby(session)["low"].transform("min")
    daily_range_final = (day_high_final - day_low_final)

    daily_range_by_day = daily_range_final.groupby(session).first()
    atr = daily_range_by_day.rolling(vol_lookback, min_periods=max(2, vol_lookback // 2)).mean().shift(1)
    atr_full = atr.reindex(session).values
    atr_series = pd.Series(atr_full, index=df.index)

    range_norm = daily_range_final / atr_series.replace(0, np.nan)

    out = pd.DataFrame({
        "pos_in_range": pos_in_range,
        "day_ret": day_ret,
        "is_last_bar": is_last_bar,
        "daily_range": daily_range_final,
        "atr": atr_series,
        "range_norm": range_norm,
        "day_high_final": day_high_final,
    }, index=df.index)

    return out


def generate_signals(df, close_pos_pct, day_ret_thresh, hold_bars, vol_lookback):
    ind = indicators(df, close_pos_pct, day_ret_thresh, hold_bars, vol_lookback)
    session = _session_keys(df)
    n = len(df)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_cond = (
        ind["is_last_bar"]
        & (ind["pos_in_range"] <= close_pos_pct)
        & (ind["day_ret"] <= day_ret_thresh)
        & (ind["range_norm"] >= 0.8)
    )
    entries = entry_cond.fillna(False)

    unique_days = pd.Series(session.unique())
    day_to_idx = {}
    idx_arr = np.arange(n)
    for i, d in zip(idx_arr, session):
        day_to_idx.setdefault(d, []).append(i)

    day_list = list(day_to_idx.keys())
    day_pos = {d: k for k, d in enumerate(day_list)}

    entry_positions = np.where(entries.values)[0]
    day_high_at_entry = ind["day_high_final"].values

    for ep in entry_positions:
        d = session[ep]
        dk = day_pos[d]

        if dk + 1 >= len(day_list):
            continue
        next_day = day_list[dk + 1]
        next_bars = day_to_idx[next_day]

        target_idx = next_bars[hold_bars - 1] if hold_bars - 1 < len(next_bars) else next_bars[-1]

        forced_exit_idx = None
        if dk + 2 < len(day_list):
            second_next_day = day_list[dk + 2]
            second_next_bars = day_to_idx[second_next_day]
            forced_exit_idx = second_next_bars[-1]
        else:
            forced_exit_idx = next_bars[-1]

        entry_high = day_high_at_entry[ep]

        exit_idx = None
        for j in next_bars:
            if df["close"].values[j] > entry_high:
                exit_idx = j
                break
            if j >= target_idx:
                exit_idx = j
                break

        if exit_idx is None:
            exit_idx = forced_exit_idx

        if forced_exit_idx is not None and exit_idx > forced_exit_idx:
            exit_idx = forced_exit_idx

        exits.iloc[exit_idx] = True

    return entries, exits