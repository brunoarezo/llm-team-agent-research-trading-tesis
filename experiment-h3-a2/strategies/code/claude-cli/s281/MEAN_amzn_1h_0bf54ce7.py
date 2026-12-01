import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "n_look": (5, 30, "int"),
    "k_atr": (0.5, 3.0, "float"),
    "gap_max": (0.1, 2.0, "float"),
    "hold_bars": (2, 20, "int"),
}


def _session_id(df):
    return pd.Series(df.index.date, index=df.index)


def indicators(df, atr_n, n_look, k_atr, gap_max, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    close_n_ago = close.shift(n_look)
    threshold = close_n_ago - k_atr * atr

    sma_look = close.rolling(n_look, min_periods=n_look).mean()

    session = _session_id(df)
    is_new_session = session != session.shift(1)

    session_open = open_.where(is_new_session).ffill()
    intraday_ret = (close - session_open) / session_open

    prev_session_close = close.shift(1).where(is_new_session).ffill()
    prev_session_close_at_open = prev_session_close.where(is_new_session).ffill()
    gap = (session_open - prev_session_close_at_open.shift(1).where(is_new_session).ffill())
    # simpler robust gap: difference between today's session open and the close
    # right before that session started, forward-filled across the session
    last_close_before_session = close.shift(1).where(is_new_session)
    last_close_before_session = last_close_before_session.ffill()
    gap_val = (session_open - last_close_before_session)
    gap_abs_atr = (gap_val.abs()) / atr

    bar_in_session = session.groupby(session).cumcount() if False else None

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["threshold"] = threshold
    out["prev_close"] = close.shift(1)
    out["sma_look"] = sma_look
    out["intraday_ret"] = intraday_ret
    out["gap_abs_atr"] = gap_abs_atr
    out["session_open"] = session_open
    return out


def generate_signals(df, atr_n, n_look, k_atr, gap_max, hold_bars):
    close = df["close"]
    ind = indicators(df, atr_n, n_look, k_atr, gap_max, hold_bars)

    session = _session_id(df)
    is_new_session = session != session.shift(1)
    next_is_new_session = is_new_session.shift(-1).fillna(True)

    prev_close_below_threshold = ind["prev_close"] < ind["threshold"].shift(1)
    intraday_negative = ind["intraday_ret"].shift(1) < 0
    gap_ok = ind["gap_abs_atr"] < gap_max

    valid = (
        prev_close_below_threshold
        & intraday_negative
        & gap_ok
        & ind["threshold"].shift(1).notna()
        & ind["sma_look"].notna()
    )

    entries = valid.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            profit_exit = close.iloc[i] > ind["sma_look"].iloc[i] if not np.isnan(ind["sma_look"].iloc[i]) else False
            time_exit = bars_held >= hold_bars
            session_end = bool(next_is_new_session.iloc[i])
            if profit_exit or time_exit or session_end:
                exits.iloc[i] = True
                in_position = False

        if (not in_position) and bool(entries.iloc[i]):
            in_position = True
            entry_idx = i
            entries.iloc[i] = True
        elif in_position:
            entries.iloc[i] = False
        else:
            entries.iloc[i] = False

    return entries, exits