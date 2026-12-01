import numpy as np
import pandas as pd

PARAM_SPACE = {
    "act_n": (5, 40, "int"),
    "drop_k": (0.5, 3.0, "float"),
    "close_pos": (0.15, 0.5, "float"),
    "hold_bars": (2, 24, "int"),
    "stop_k": (0.5, 3.0, "float"),
}


def _hourly_stats(df, act_n):
    """Para cada barra, mediana rodante (previa) de volumen y de |retorno|
    de las apariciones anteriores de la misma hora, calculadas solo con
    información estrictamente anterior a la barra actual."""
    hours = df.index.hour
    ret = df["close"].pct_change()

    vol_med = pd.Series(index=df.index, dtype=float)
    ret_std = pd.Series(index=df.index, dtype=float)

    vol_by_hour = {}
    ret_by_hour = {}

    vol_vals = df["volume"].values
    ret_vals = ret.values
    idx = df.index

    for i in range(len(df)):
        h = hours[i]
        hist_v = vol_by_hour.get(h)
        hist_r = ret_by_hour.get(h)

        if hist_v is not None and len(hist_v) > 0:
            vol_med.iloc[i] = np.median(hist_v[-act_n:])
        else:
            vol_med.iloc[i] = np.nan

        if hist_r is not None and len(hist_r) >= 2:
            ret_std.iloc[i] = np.std(hist_r[-act_n:], ddof=0)
        else:
            ret_std.iloc[i] = np.nan

        v = vol_vals[i]
        r = ret_vals[i]
        if not np.isnan(v):
            vol_by_hour.setdefault(h, []).append(v)
        if not np.isnan(r):
            ret_by_hour.setdefault(h, []).append(r)

    return vol_med, ret_std


def indicators(df, act_n, drop_k, close_pos, hold_bars, stop_k):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    vol_med, ret_std = _hourly_stats(df, act_n)
    ret1 = close.pct_change()

    hours = pd.Series(df.index.hour, index=df.index)

    # hora ilíquida del día: la de mediana de volumen más baja entre las
    # horas ya observadas hasta ese momento del mismo día (usa solo vol_med,
    # que a su vez solo usa historia previa)
    df_day = df.index.date
    day_series = pd.Series(df_day, index=df.index)

    illiquid_hour = pd.Series(index=df.index, dtype=float)
    day_min = {}
    for i in range(len(df)):
        d = df_day[i]
        h = hours.iloc[i]
        vm = vol_med.iloc[i]
        if d not in day_min:
            day_min[d] = {}
        if not np.isnan(vm):
            day_min[d][h] = vm
        if len(day_min[d]) > 0:
            illiquid_hour.iloc[i] = min(day_min[d], key=day_min[d].get)
        else:
            illiquid_hour.iloc[i] = np.nan

    is_illiquid_hour = (hours == illiquid_hour)

    bar_range = (high - low).replace(0, np.nan)
    close_pos_in_range = (close - low) / bar_range

    drop_threshold = drop_k * ret_std

    out = pd.DataFrame(index=df.index)
    out["vol_med"] = vol_med
    out["ret_std"] = ret_std
    out["ret1"] = ret1
    out["illiquid_hour"] = illiquid_hour
    out["is_illiquid_hour"] = is_illiquid_hour.astype(float)
    out["close_pos_in_range"] = close_pos_in_range
    out["drop_threshold"] = drop_threshold
    return out


def generate_signals(df, act_n, drop_k, close_pos, hold_bars, stop_k):
    ind = indicators(df, act_n, drop_k, close_pos, hold_bars, stop_k)

    close = df["close"]
    high = df["high"]
    low = df["low"]

    cond_hour = ind["is_illiquid_hour"] == 1.0
    cond_drop = (ind["ret1"] < 0) & (ind["ret1"].abs() > ind["drop_threshold"])
    cond_pos = ind["close_pos_in_range"] < close_pos

    valid = ind["ret_std"].notna() & ind["vol_med"].notna() & ind["close_pos_in_range"].notna()

    entry_signal = (cond_hour & cond_drop & cond_pos & valid).fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    entry_idx = np.where(entry_signal.values)[0]

    high_vals = high.values
    low_vals = low.values

    in_position = False
    entry_i = -1
    entry_high = np.nan
    entry_range = np.nan
    entry_ptr = 0
    entry_set = set(entry_idx.tolist())

    for i in range(n):
        if in_position:
            bars_held = i - entry_i
            hit_target = high_vals[i] >= entry_high
            hit_stop = (entry_high - low_vals[i]) >= stop_k * entry_range if not np.isnan(entry_range) else False
            time_up = bars_held >= hold_bars
            if hit_target or hit_stop or time_up:
                exits[i] = True
                in_position = False

        if not in_position and i in entry_set:
            entries[i] = True
            in_position = True
            entry_i = i
            entry_high = high_vals[i]
            entry_range = high_vals[i] - low_vals[i]

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s