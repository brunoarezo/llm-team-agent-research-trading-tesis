import pandas as pd
import numpy as np

PARAM_SPACE = {
    "gap_mult": (0.1, 1.5, "float"),
    "trail_mult": (1.0, 4.0, "float"),
    "atr_len": (5, 30, "int"),
}


def _session_date(index):
    return pd.Series(index.date, index=index)


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, gap_mult, trail_mult, atr_len):
    dates = _session_date(df.index)
    is_new_session = dates.values != pd.Series(dates.values).shift(1).values
    is_new_session[0] = True
    is_first_bar = pd.Series(is_new_session, index=df.index)

    tr = _true_range(df)
    atr = tr.rolling(window=atr_len, min_periods=atr_len).mean()
    atr_prev = atr.shift(1)

    # Previous session's close and high: computed per session using groupby,
    # only ever referencing bars from sessions strictly before the current one.
    sess_id = pd.Series(dates.values, index=df.index)
    session_high = df.groupby(sess_id)["high"].cummax()
    session_close_last = df["close"]

    # Map each bar's session to the previous session's final high/close.
    # Build per-session summary using only completed (past) sessions.
    df_sess = pd.DataFrame({"sess": sess_id.values, "high": df["high"].values,
                            "close": df["close"].values}, index=df.index)
    session_final_high = df_sess.groupby("sess")["high"].max()
    session_final_close = df_sess.groupby("sess")["close"].last()

    unique_sessions = list(session_final_high.index)
    prev_sess_map_high = {}
    prev_sess_map_close = {}
    for i, s in enumerate(unique_sessions):
        if i == 0:
            prev_sess_map_high[s] = np.nan
            prev_sess_map_close[s] = np.nan
        else:
            prev_sess_map_high[s] = session_final_high.iloc[i - 1]
            prev_sess_map_close[s] = session_final_close.iloc[i - 1]

    prev_day_high = sess_id.map(prev_sess_map_high)
    prev_day_close = sess_id.map(prev_sess_map_close)

    session_open = df.groupby(sess_id)["open"].transform("first")

    gap_size = session_open - prev_day_close
    gap_threshold = gap_mult * atr_prev

    first_hour_close = df["close"]
    first_hour_open = df["open"]

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["is_first_bar"] = is_first_bar.astype(float)
    out["prev_day_high"] = prev_day_high
    out["prev_day_close"] = prev_day_close
    out["session_open"] = session_open
    out["gap_size"] = gap_size
    out["gap_threshold"] = gap_threshold
    out["first_hour_close"] = first_hour_close
    out["first_hour_open"] = first_hour_open
    out["sess_id"] = sess_id.astype(str).values
    return out


def generate_signals(df, gap_mult, trail_mult, atr_len):
    ind = indicators(df, gap_mult, trail_mult, atr_len)
    n = len(df)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    dates = _session_date(df.index)
    sess_ids = ind["sess_id"].values

    # identify last bar index of each session (for forced close)
    last_bar_of_session = {}
    for i, s in enumerate(sess_ids):
        last_bar_of_session[s] = i

    is_first_bar = ind["is_first_bar"].values.astype(bool)
    prev_day_high = ind["prev_day_high"].values
    gap_size = ind["gap_size"].values
    gap_threshold = ind["gap_threshold"].values
    fh_close = ind["first_hour_close"].values
    fh_open = ind["first_hour_open"].values
    atr = ind["atr"].values
    close = df["close"].values

    in_position = False
    entry_pending = False
    max_close_since_entry = -np.inf
    current_sess = None

    for i in range(n):
        s = sess_ids[i]

        # Handle pending entry from previous bar's first-hour confirmation
        if entry_pending and not in_position:
            entries.iloc[i] = True
            in_position = True
            entry_pending = False
            max_close_since_entry = close[i]
            current_sess = s

        if in_position:
            # update trailing max of closes
            if close[i] > max_close_since_entry:
                max_close_since_entry = close[i]

            is_last_bar_of_sess = (last_bar_of_session.get(s, -1) == i)

            trail_stop_hit = False
            if not np.isnan(atr[i]):
                trail_stop_hit = close[i] <= (max_close_since_entry - trail_mult * atr[i])

            refuted = (not np.isnan(prev_day_high[i])) and (close[i] < prev_day_high[i])

            if trail_stop_hit or refuted or is_last_bar_of_sess:
                exits.iloc[i] = True
                in_position = False
                max_close_since_entry = -np.inf
                current_sess = None

        # Check entry condition at the first bar of a session (confirmation bar)
        if is_first_bar[i] and not in_position and not entry_pending:
            valid_gap = (not np.isnan(gap_threshold[i])) and (gap_size[i] >= gap_threshold[i])
            above_prev_high = (not np.isnan(prev_day_high[i])) and (fh_close[i] > prev_day_high[i])
            bullish_bar = fh_close[i] > fh_open[i]

            if valid_gap and above_prev_high and bullish_bar:
                entry_pending = True

    return entries, exits