import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "k_gap": (0.5, 3.0, "float"),
    "g_max": (2.0, 6.0, "float"),
    "hold_max": (2, 15, "int"),
    "stop_atr": (0.5, 4.0, "float"),
}


def _atr(df, n):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(n, min_periods=n).mean()


def _session_markers(df):
    day = df.index.normalize()
    is_first_bar = day != day.to_series().shift(1).values
    is_first_bar = pd.Series(is_first_bar, index=df.index)
    is_first_bar.iloc[0] = True
    return day, is_first_bar


def indicators(df, atr_n, k_gap, g_max, hold_max, stop_atr):
    atr = _atr(df, atr_n)
    day, is_first_bar = _session_markers(df)

    prev_day_last_close = df["close"].where(is_first_bar.shift(-1).fillna(False).astype(bool))
    # build close_prev and atr_prev using only past, already-closed bars:
    # close_prev = close of the bar immediately preceding the first bar of the day
    close_prev = df["close"].shift(1)
    atr_prev = atr.shift(1)

    open_d = df["open"].where(is_first_bar)
    close_prev_at_first = close_prev.where(is_first_bar)
    atr_prev_at_first = atr_prev.where(is_first_bar)

    gap = (open_d - close_prev_at_first) / atr_prev_at_first
    gap = gap.reindex(df.index)
    gap_ffill_within_day = gap.groupby(day).transform(lambda s: s.ffill())

    close_prev_ffill = close_prev_at_first.groupby(day).transform(lambda s: s.ffill())
    atr_ffill = atr_prev_at_first.groupby(day).transform(lambda s: s.ffill())

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["is_first_bar"] = is_first_bar
    out["gap_norm"] = gap_ffill_within_day
    out["close_prev"] = close_prev_ffill
    out["atr_ref"] = atr_ffill
    return out


def generate_signals(df, atr_n, k_gap, g_max, hold_max, stop_atr):
    ind = indicators(df, atr_n, k_gap, g_max, hold_max, stop_atr)
    day, is_first_bar = _session_markers(df)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    gap_norm = ind["gap_norm"]
    close_prev = ind["close_prev"]
    atr_ref = ind["atr_ref"]

    first_bar_idx = np.flatnonzero(is_first_bar.values)

    # condition on first bar of each day: gap down beyond k_gap but not beyond g_max,
    # and first bar itself closes below its own open (forced flow continuing)
    first_bar_close_below_open = (df["close"] < df["open"])

    gap_condition = (gap_norm < -k_gap) & (gap_norm.abs() < g_max)
    setup_on_first_bar = gap_condition & first_bar_close_below_open & is_first_bar

    entry_price = None
    entry_pos = None
    entry_day = None
    stop_level = None

    for i in range(n):
        if entry_pos is not None:
            bars_held = i - entry_pos
            cur_day = day[i]
            day_changed = cur_day != entry_day
            close_i = df["close"].iloc[i]

            gap_closed = close_i >= close_prev.iloc[entry_pos]
            stop_hit = close_i < (entry_price - stop_atr * atr_ref.iloc[entry_pos])
            time_up = bars_held >= hold_max

            if gap_closed or stop_hit or time_up or day_changed:
                exits.iloc[i] = True
                entry_pos = None
                entry_price = None
                entry_day = None
                stop_level = None
                continue

        else:
            # entry: on the bar AFTER the first bar of the day, if setup fired on
            # the first bar (i-1) and we are still within the same day
            if i > 0 and setup_on_first_bar.iloc[i - 1] and day[i] == day[i - 1]:
                entries.iloc[i] = True
                entry_pos = i
                entry_price = df["open"].iloc[i]
                entry_day = day[i]

    return entries, exits