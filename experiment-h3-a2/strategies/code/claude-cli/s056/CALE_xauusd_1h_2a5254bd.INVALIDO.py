import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ret_thr": (0.001, 0.02, "float"),
    "k": (2, 12, "int"),
    "n_sem": (4, 26, "int"),
    "hold_bars": (4, 48, "int"),
    "stop_atr": (1.0, 4.0, "float"),
}


def indicators(df, ret_thr, k, n_sem, hold_bars, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]
    idx = df.index

    dow = pd.Series(idx.dayofweek, index=idx)
    iso = idx.isocalendar()
    week_id = (iso["year"].astype(int) * 100 + iso["week"].astype(int))
    week_id = pd.Series(week_id.values, index=idx)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14, min_periods=14).mean()

    close_k_ago = close.shift(k)

    is_friday = (dow == 4)

    friday_close_by_week = close[is_friday].groupby(week_id[is_friday]).last()
    friday_closek_by_week = close_k_ago[is_friday].groupby(week_id[is_friday]).last()
    friday_vol_by_week = volume[is_friday].groupby(week_id[is_friday]).sum()

    r_v_by_week = friday_close_by_week / friday_closek_by_week - 1.0

    min_p = max(2, n_sem // 2)
    vol_median_by_week = (
        friday_vol_by_week.rolling(n_sem, min_periods=min_p).median().shift(1)
    )

    weeks_sorted = np.sort(week_id.unique())
    next_week_map = {
        weeks_sorted[i]: weeks_sorted[i + 1] for i in range(len(weeks_sorted) - 1)
    }

    def _shift_to_next_week(s):
        out = {}
        for w, v in s.items():
            nxt = next_week_map.get(w)
            if nxt is not None:
                out[nxt] = v
        return pd.Series(out)

    r_v_applied = _shift_to_next_week(r_v_by_week)
    vol_applied = _shift_to_next_week(friday_vol_by_week)
    vol_median_applied = _shift_to_next_week(vol_median_by_week)

    r_v_full = week_id.map(r_v_applied)
    friday_vol_full = week_id.map(vol_applied)
    vol_median_full = week_id.map(vol_median_applied)

    is_monday = (dow == 0)
    prev_dow = dow.shift(1)
    is_first_monday_bar = (is_monday & (prev_dow != 0)).fillna(False)

    out = pd.DataFrame(index=idx)
    out["r_v"] = r_v_full
    out["friday_vol"] = friday_vol_full
    out["vol_median"] = vol_median_full
    out["atr14"] = atr14
    out["is_first_monday_bar"] = is_first_monday_bar.astype(float)
    return out


def generate_signals(df, ret_thr, k, n_sem, hold_bars, stop_atr):
    ind = indicators(df, ret_thr, k, n_sem, hold_bars, stop_atr)
    close = df["close"]
    low = df["low"]
    n = len(df)

    raw_entry_cond = (
        (ind["is_first_monday_bar"] > 0.5)
        & (ind["r_v"] <= -ret_thr)
        & (ind["friday_vol"] > ind["vol_median"])
    ).fillna(False)

    close_vals = close.values
    low_vals = low.values
    atr_vals = ind["atr14"].values
    cond_vals = raw_entry_cond.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_left = 0
    stop_level = -np.inf

    for i in range(n):
        if not in_position:
            if cond_vals[i] and not np.isnan(atr_vals[i]):
                entries_arr[i] = True
                in_position = True
                bars_left = hold_bars
                stop_level = close_vals[i] - stop_atr * atr_vals[i]
        else:
            bars_left -= 1
            hit_stop = low_vals[i] <= stop_level
            if hit_stop or bars_left <= 0:
                exits_arr[i] = True
                in_position = False

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits