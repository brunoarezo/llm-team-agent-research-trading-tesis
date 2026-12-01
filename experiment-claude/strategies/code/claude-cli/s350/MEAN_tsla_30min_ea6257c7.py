import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_len": (5, 30, "int"),
    "gap_min": (0.3, 2.0, "float"),
    "regime_len": (20, 100, "int"),
    "hold_bars": (3, 20, "int"),
}


def _session_id(index):
    return pd.Series(index.date, index=index)


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def _session_first_bar_mask(sess_id):
    return sess_id != sess_id.shift(1)


def _prev_session_close(df, sess_id, first_mask):
    close_prev_session = pd.Series(np.nan, index=df.index)
    last_close = np.nan
    prev_sess = None
    for ts in df.index:
        cur_sess = sess_id.loc[ts]
        if prev_sess is not None and cur_sess != prev_sess:
            last_close = df["close"].loc[ts_prev]
        close_prev_session.loc[ts] = last_close
        ts_prev = ts
        prev_sess = cur_sess
    return close_prev_session


def indicators(df, atr_len, gap_min, regime_len, hold_bars):
    sess_id = _session_id(df.index)
    first_mask = _session_first_bar_mask(sess_id)

    tr = _true_range(df)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()

    prev_session_close = _prev_session_close(df, sess_id, first_mask)

    gap_atr = (df["open"] - prev_session_close) / atr

    bar_bullish = df["close"] > df["open"]

    regime_sma = df["close"].rolling(regime_len, min_periods=regime_len).mean()
    regime_ok = df["close"] > regime_sma

    is_first_bar = first_mask

    out = pd.DataFrame(
        {
            "atr": atr,
            "prev_session_close": prev_session_close,
            "gap_atr": gap_atr,
            "bar_bullish": bar_bullish.astype(float),
            "regime_sma": regime_sma,
            "regime_ok": regime_ok.astype(float),
            "is_first_bar": is_first_bar.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_len, gap_min, regime_len, hold_bars):
    ind = indicators(df, atr_len, gap_min, regime_len, hold_bars)
    sess_id = _session_id(df.index)

    entry_condition = (
        (ind["is_first_bar"] > 0)
        & (ind["gap_atr"] < -gap_min)
        & (ind["bar_bullish"] > 0)
        & (ind["regime_ok"] > 0)
        & ind["gap_atr"].notna()
        & ind["regime_sma"].notna()
    )

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    n = len(df)
    idx = df.index
    in_position = False
    entry_pos = None
    stop_level = None
    target_level = None
    entry_session = None

    sess_arr = sess_id.values
    unique_sessions = pd.unique(sess_arr)
    # map each session to its last bar position for "end of next session" cap
    session_positions = {}
    for pos, s in enumerate(sess_arr):
        session_positions.setdefault(s, []).append(pos)

    session_order = list(dict.fromkeys(sess_arr))
    session_index_map = {s: i for i, s in enumerate(session_order)}

    for i in range(n):
        if not in_position:
            if bool(entry_condition.iloc[i]):
                entries.iloc[i] = True
                in_position = True
                entry_pos = i
                stop_level = df["low"].iloc[i]
                target_level = ind["prev_session_close"].iloc[i]
                entry_session = sess_arr[i]
        else:
            cur_close = df["close"].iloc[i]
            bars_since_entry = i - entry_pos

            # cap: end of session following the entry session
            entry_sess_idx = session_index_map[entry_session]
            cur_sess_idx = session_index_map[sess_arr[i]]
            session_cap_reached = cur_sess_idx >= entry_sess_idx + 2

            hit_target = (target_level is not None) and (not np.isnan(target_level)) and (cur_close >= target_level)
            hit_stop = cur_close <= stop_level
            hit_hold = bars_since_entry >= hold_bars

            if hit_target or hit_stop or hit_hold or session_cap_reached:
                exits.iloc[i] = True
                in_position = False
                entry_pos = None
                stop_level = None
                target_level = None
                entry_session = None

    return entries, exits