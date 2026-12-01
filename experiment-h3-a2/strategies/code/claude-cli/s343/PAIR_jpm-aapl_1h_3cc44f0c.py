import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (5, 60, "int"),
    "vol_window": (20, 120, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.2, 1.5, "float"),
    "hold_max": (5, 60, "int"),
}


def _normalized_return(df, lookback, vol_window):
    log_close = np.log(df["close"])
    log_ret_1 = log_close.diff()
    cum_ret = log_close - log_close.shift(lookback)
    vol = log_ret_1.rolling(vol_window).std()
    return cum_ret / vol


def _bar_index_in_session(df):
    dates = df.index.normalize()
    same_as_prev = dates.to_series().reset_index(drop=True)
    is_new_session = (same_as_prev != same_as_prev.shift(1))
    # cumulative count of bars since session start, reset at each new session
    group = is_new_session.cumsum()
    bar_pos = group.groupby(group).cumcount()
    bar_pos.index = df.index
    return bar_pos


def indicators(df_a, df_b, lookback, vol_window, z_entry, z_exit, hold_max):
    norm_ret_a = _normalized_return(df_a, lookback, vol_window)
    norm_ret_b = _normalized_return(df_b, lookback, vol_window)

    spread = norm_ret_a - norm_ret_b
    spread_mean = spread.rolling(vol_window).mean()
    spread_std = spread.rolling(vol_window).std()
    zscore = (spread - spread_mean) / spread_std

    bar_pos = _bar_index_in_session(df_a)
    is_not_first_bar = bar_pos > 0

    out = pd.DataFrame(index=df_a.index)
    out["norm_ret_a"] = norm_ret_a
    out["norm_ret_b"] = norm_ret_b
    out["spread"] = spread
    out["spread_mean"] = spread_mean
    out["spread_std"] = spread_std
    out["zscore"] = zscore
    out["bar_pos_in_session"] = bar_pos
    out["is_not_first_bar"] = is_not_first_bar
    return out


def generate_signals(df_a, df_b, lookback, vol_window, z_entry, z_exit, hold_max):
    ind = indicators(df_a, df_b, lookback, vol_window, z_entry, z_exit, hold_max)
    z = ind["zscore"]
    not_first_bar = ind["is_not_first_bar"]

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    valid = z.notna()

    long_raw_entry = valid & not_first_bar & (z < -z_entry)
    short_raw_entry = valid & not_first_bar & (z > z_entry)

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    z_vals = z.values
    long_entry_vals = long_raw_entry.values
    short_entry_vals = short_raw_entry.values
    valid_vals = valid.values

    el = np.zeros(n, dtype=bool)
    sl = np.zeros(n, dtype=bool)
    ec = np.zeros(n, dtype=bool)
    sc = np.zeros(n, dtype=bool)

    for i in range(n):
        if not valid_vals[i]:
            if position != 0:
                bars_in_pos += 1
            continue

        if position == 0:
            if long_entry_vals[i]:
                position = 1
                bars_in_pos = 0
                el[i] = True
            elif short_entry_vals[i]:
                position = -1
                bars_in_pos = 0
                ec[i] = True
        elif position == 1:
            bars_in_pos += 1
            if z_vals[i] > -z_exit or bars_in_pos >= hold_max:
                sl[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if z_vals[i] < z_exit or bars_in_pos >= hold_max:
                sc[i] = True
                position = 0
                bars_in_pos = 0

    entradas_largo = pd.Series(el, index=df_a.index)
    salidas_largo = pd.Series(sl, index=df_a.index)
    entradas_corto = pd.Series(ec, index=df_a.index)
    salidas_corto = pd.Series(sc, index=df_a.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto