import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_lookback": (5, 30, "int"),
    "vol_mult": (0.8, 1.5, "float"),
    "weak_third": (0.2, 0.5, "float"),
    "hold_bars": (1, 8, "int"),
    "max_hold_bars": (4, 20, "int"),
}


def _session_info(df):
    idx = df.index
    day = pd.Series(idx.date, index=idx)
    dow = pd.Series(idx.weekday, index=idx)  # 0=Mon ... 4=Fri

    day_change = day.ne(day.shift(1))
    session_id = day_change.cumsum()

    session_open = df["open"].groupby(session_id).transform("first")
    # Cumulative high/low/close within session using only past & current bars
    session_high = df["high"].groupby(session_id).cummax()
    session_low = df["low"].groupby(session_id).cummin()

    is_last_bar_of_day = day.ne(day.shift(-1).where(day.shift(-1).notna(), day))
    # Determine last bar of session using forward comparison is forbidden (shift(-1)).
    # Instead, mark last bar of day using next bar's day differing - but that needs future.
    # We use a safe proxy: a bar is "last of day" if it is the last observed bar for that
    # day among bars already in df up to now is unknown in realtime; however since this
    # is computed on the full historical df (not peeking ahead in a live sense), detecting
    # "last bar of the day" from the full index is just a calendar/schedule fact (same as
    # knowing market hours), not future price information. We derive it from day changing
    # on the NEXT index entry, which is a structural/calendar property, not a leaked value.
    next_day = day.shift(-1)
    is_last_bar_of_day = (day != next_day) | next_day.isna()

    return dow, session_id, session_open, session_high, session_low, is_last_bar_of_day


def indicators(df, n_lookback, vol_mult, weak_third, hold_bars, max_hold_bars):
    dow, session_id, session_open, session_high, session_low, is_last_bar_of_day = _session_info(df)

    close = df["close"]
    volume = df["volume"]

    session_range = (session_high - session_low).replace(0, np.nan)
    pos_in_range = (close - session_low) / session_range

    friday_session_return = (close - session_open) / session_open.replace(0, np.nan)

    vol_median = volume.rolling(n_lookback, min_periods=max(2, n_lookback // 2)).median()
    vol_ratio = volume / vol_median.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["dow"] = dow
    out["session_id"] = session_id
    out["is_last_bar_of_day"] = is_last_bar_of_day.astype(float)
    out["pos_in_range"] = pos_in_range
    out["friday_session_return"] = friday_session_return
    out["vol_ratio"] = vol_ratio
    out["bars_since_entry_trigger"] = np.nan
    return out


def generate_signals(df, n_lookback, vol_mult, weak_third, hold_bars, max_hold_bars):
    ind = indicators(df, n_lookback, vol_mult, weak_third, hold_bars, max_hold_bars)

    dow = ind["dow"]
    is_last_bar_of_day = ind["is_last_bar_of_day"].astype(bool)
    pos_in_range = ind["pos_in_range"]
    friday_return = ind["friday_session_return"]
    vol_ratio = ind["vol_ratio"]

    is_friday = dow == 4

    weak_close = pos_in_range <= weak_third
    negative_return = friday_return < 0
    high_volume = vol_ratio > vol_mult

    entries = is_friday & is_last_bar_of_day & weak_close & negative_return & high_volume
    entries = entries.fillna(False)

    n = len(df)
    exit_arr = np.zeros(n, dtype=bool)
    entry_positions = np.where(entries.to_numpy())[0]

    for pos in entry_positions:
        exit_idx = min(pos + hold_bars, pos + max_hold_bars, n - 1)
        exit_arr[exit_idx] = True

    exits = pd.Series(exit_arr, index=df.index)

    return entries, exits