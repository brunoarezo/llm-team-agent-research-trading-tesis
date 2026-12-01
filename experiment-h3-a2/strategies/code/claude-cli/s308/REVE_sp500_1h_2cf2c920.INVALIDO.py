import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "k_min": (0.2, 2.0, "float"),
    "k_max": (2.0, 6.0, "float"),
    "lower_third": (0.15, 0.5, "float"),
    "k_stop": (0.5, 4.0, "float"),
}


def _session_id(index):
    return pd.Series(index.date, index=index)


def _atr(df, atr_n):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    return atr


def indicators(df, atr_n, k_min, k_max, lower_third, k_stop):
    sess = _session_id(df.index)

    open_primera = df.groupby(sess)["open"].transform("first")
    high_sesion = df.groupby(sess)["high"].cummax()
    low_sesion = df.groupby(sess)["low"].cummin()

    atr = _atr(df, atr_n)

    is_last_bar = sess != sess.shift(-1)
    is_last_bar = is_last_bar.fillna(False)

    close_ultima = df["close"]
    session_return = close_ultima - open_primera
    drop_atr = (open_primera - close_ultima) / atr.replace(0, np.nan)

    range_sesion = (high_sesion - low_sesion)
    close_pos_in_range = (close_ultima - low_sesion) / range_sesion.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["open_primera"] = open_primera
    out["high_sesion"] = high_sesion
    out["low_sesion"] = low_sesion
    out["is_last_bar"] = is_last_bar.astype(float)
    out["session_return"] = session_return
    out["drop_atr"] = drop_atr
    out["close_pos_in_range"] = close_pos_in_range
    return out


def generate_signals(df, atr_n, k_min, k_max, lower_third, k_stop):
    ind = indicators(df, atr_n, k_min, k_max, lower_third, k_stop)

    is_last_bar = ind["is_last_bar"] > 0.5
    session_negative = ind["session_return"] < 0
    drop_ok_min = ind["drop_atr"] >= k_min
    drop_ok_max = ind["drop_atr"] <= k_max
    close_weak = ind["close_pos_in_range"] <= lower_third

    entries = is_last_bar & session_negative & drop_ok_min & drop_ok_max & close_weak
    entries = entries.fillna(False)

    sess = _session_id(df.index)
    first_bar_of_session = sess != sess.shift(1)
    first_bar_of_session = first_bar_of_session.fillna(False)

    entry_price = pd.Series(np.where(entries, df["close"], np.nan), index=df.index).ffill()
    entry_atr = pd.Series(np.where(entries, ind["atr"], np.nan), index=df.index).ffill()

    in_position = entries.copy()
    holding = False
    exits = pd.Series(False, index=df.index)
    curr_entry_price = np.nan
    curr_entry_atr = np.nan

    close_vals = df["close"].values
    entries_vals = entries.values
    first_bar_vals = first_bar_of_session.values
    stop_level_hit = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if not holding and entries_vals[i]:
            holding = True
            curr_entry_price = close_vals[i]
            curr_entry_atr = entry_atr.values[i] if not np.isnan(entry_atr.values[i]) else np.nan
            continue
        if holding:
            exit_now = False
            if first_bar_vals[i]:
                exit_now = True
            elif not np.isnan(curr_entry_atr) and close_vals[i] <= curr_entry_price - k_stop * curr_entry_atr:
                exit_now = True
            if exit_now:
                exits.iloc[i] = True
                holding = False
                curr_entry_price = np.nan
                curr_entry_atr = np.nan

    return entries, exits