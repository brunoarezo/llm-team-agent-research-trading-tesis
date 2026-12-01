import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_period": (5, 30, "int"),
    "gap_atr": (0.2, 1.5, "float"),
    "tol": (0.05, 0.6, "float"),
    "target_atr": (0.5, 4.0, "float"),
    "stop_atr": (0.5, 4.0, "float"),
}


def _session_markers(df):
    session_date = df.index.normalize()
    prev_date = pd.Series(session_date, index=df.index).shift(1)
    is_first_bar = session_date != prev_date
    is_first_bar.iloc[0] = True
    return pd.Series(session_date, index=df.index), is_first_bar


def _atr(df, atr_period):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()
    return atr


def indicators(df, atr_period, gap_atr, tol, target_atr, stop_atr):
    session_date, is_first_bar = _session_markers(df)

    atr = _atr(df, atr_period)
    atr_closed = atr.shift(1)

    prev_session_close = df["close"].shift(1)

    gap = (df["open"] - prev_session_close) / atr_closed
    gap_signal = gap.where(is_first_bar)

    bar_range = (df["high"] - df["low"]).replace(0.0, np.nan)
    close_above_low_frac = (df["close"] - df["low"]) / bar_range

    out = pd.DataFrame(index=df.index)
    out["session_date"] = session_date
    out["is_first_bar"] = is_first_bar
    out["atr"] = atr
    out["atr_closed"] = atr_closed
    out["gap"] = gap
    out["gap_signal"] = gap_signal
    out["close_above_low_frac"] = close_above_low_frac
    out["bar_range"] = bar_range
    return out


def generate_signals(df, atr_period, gap_atr, tol, target_atr, stop_atr):
    ind = indicators(df, atr_period, gap_atr, tol, target_atr, stop_atr)

    is_first_bar = ind["is_first_bar"]
    gap = ind["gap"]
    close_above_low_frac = ind["close_above_low_frac"]
    atr_closed = ind["atr_closed"]
    session_date = ind["session_date"]

    big_negative_gap = gap < -gap_atr
    absorbed = close_above_low_frac > tol

    entry_condition = is_first_bar & big_negative_gap & absorbed & atr_closed.notna()

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = np.nan
    target_price = np.nan
    stop_price = np.nan
    entry_session = None

    close_vals = df["close"].values
    high_vals = df["high"].values
    low_vals = df["low"].values
    session_vals = session_date.values
    entry_cond_vals = entry_condition.values
    atr_vals = atr_closed.values

    is_last_bar_of_session = np.empty(n, dtype=bool)
    for i in range(n):
        if i == n - 1:
            is_last_bar_of_session[i] = True
        else:
            is_last_bar_of_session[i] = session_vals[i] != session_vals[i + 1]

    for i in range(n):
        if in_position:
            exit_now = False

            if high_vals[i] >= target_price:
                exit_now = True
            if low_vals[i] <= stop_price:
                exit_now = True
            if is_last_bar_of_session[i]:
                exit_now = True
            if session_vals[i] != entry_session:
                exit_now = True

            if exit_now:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                target_price = np.nan
                stop_price = np.nan
                entry_session = None
                continue

        if (not in_position) and entry_cond_vals[i]:
            entries.iloc[i] = True
            in_position = True
            entry_price = close_vals[i]
            atr_i = atr_vals[i]
            target_price = entry_price + target_atr * atr_i
            stop_price = entry_price - stop_atr * atr_i
            entry_session = session_vals[i]

            if is_last_bar_of_session[i]:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                target_price = np.nan
                stop_price = np.nan
                entry_session = None

    return entries, exits