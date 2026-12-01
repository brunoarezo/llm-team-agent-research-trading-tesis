import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_vol": (10, 60, "int"),
    "k_entry": (0.5, 3.0, "float"),
    "s_stop": (0.5, 3.0, "float"),
    "hold_max": (6, 48, "int"),
    "reopen_hour": (0, 12, "int"),
}


def _friday_close_ffill(df):
    # Última barra materializada del viernes, propagada hacia adelante
    # sin usar información futura: solo valores ya conocidos hasta la barra actual.
    is_friday = df.index.dayofweek == 4
    friday_close = df["close"].where(is_friday)
    return friday_close.ffill()


def indicators(df, n_vol, k_entry, s_stop, hold_max, reopen_hour):
    ret = df["close"].pct_change()
    vol = ret.rolling(n_vol, min_periods=n_vol).std()

    friday_close_ff = _friday_close_ffill(df)
    cum_ret_from_friday = df["close"] / friday_close_ff - 1.0

    bar_range = (df["high"] - df["low"]).replace(0, np.nan)
    close_pos_in_range = (df["close"] - df["low"]) / bar_range

    is_weekend = df.index.dayofweek.isin([5, 6])
    hour = df.index.hour
    is_monday_reopen = (df.index.dayofweek == 0) & (hour >= reopen_hour)

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["vol"] = vol
    out["friday_close_ff"] = friday_close_ff
    out["cum_ret_from_friday"] = cum_ret_from_friday
    out["close_pos_in_range"] = close_pos_in_range
    out["is_weekend"] = is_weekend
    out["is_monday_reopen"] = is_monday_reopen
    out["entry_threshold"] = -k_entry * vol
    out["stop_threshold"] = -s_stop * vol
    return out


def generate_signals(df, n_vol, k_entry, s_stop, hold_max, reopen_hour):
    ind = indicators(df, n_vol, k_entry, s_stop, hold_max, reopen_hour)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    cum_ret_from_friday = ind["cum_ret_from_friday"].to_numpy()
    close_pos = ind["close_pos_in_range"].to_numpy()
    entry_thr = ind["entry_threshold"].to_numpy()
    stop_thr = ind["stop_threshold"].to_numpy()
    is_weekend = ind["is_weekend"].to_numpy()
    is_monday_reopen = ind["is_monday_reopen"].to_numpy()
    close_arr = df["close"].to_numpy()
    friday_close_ff = ind["friday_close_ff"].to_numpy()

    in_position = False
    entry_idx = -1
    entry_price = np.nan

    for i in range(n):
        if not in_position:
            cond_calendar = is_weekend[i]
            cond_drop = (not np.isnan(entry_thr[i])) and (not np.isnan(cum_ret_from_friday[i])) and (
                cum_ret_from_friday[i] < entry_thr[i]
            )
            cond_lower_third = (not np.isnan(close_pos[i])) and (close_pos[i] < (1.0 / 3.0))

            if cond_calendar and cond_drop and cond_lower_third:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_price = close_arr[i]
        else:
            bars_held = i - entry_idx
            price_recovered = (
                not np.isnan(friday_close_ff[i]) and close_arr[i] >= friday_close_ff[i]
            )
            ret_from_entry = (close_arr[i] / entry_price) - 1.0
            stop_hit = (not np.isnan(stop_thr[entry_idx])) and (ret_from_entry < stop_thr[entry_idx])
            reopen_hit = is_monday_reopen[i]
            force_exit = bars_held >= hold_max

            if reopen_hit or price_recovered or stop_hit or force_exit:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan

    return entries, exits