import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "close_bars": (1, 4, "int"),
    "close_sigma": (0.5, 3.0, "float"),
    "trend_bars": (150, 500, "int"),
    "vol_lookback": (100, 300, "int"),
    "exit_bars": (1, 4, "int"),
}


def _session_id(index):
    return pd.Series(index.date, index=index)


def indicators(df, close_bars, close_sigma, trend_bars, vol_lookback, exit_bars):
    close = df["close"]
    open_ = df["open"]
    low = df["low"]

    sess = _session_id(df.index)
    is_first_bar = sess.ne(sess.shift(1)).fillna(True)
    session_group = sess.cumsum() if False else sess  # placeholder not used

    # open of first bar of each session, carried forward within the session
    session_open = open_.where(is_first_bar).ffill()

    # return over the last close_bars bars (close vs close close_bars ago)
    close_bars_ret = close / close.shift(close_bars) - 1.0

    # rolling std of that same close_bars-bar return, over vol_lookback bars (causal)
    rolling_std = close_bars_ret.rolling(vol_lookback, min_periods=max(10, vol_lookback // 3)).std()

    # full-session return: current close vs session open
    session_ret = close / session_open - 1.0

    # trend filter: simple moving average of close over trend_bars
    trend_ma = close.rolling(trend_bars, min_periods=max(20, trend_bars // 5)).mean()

    low_of_bar = low

    out = pd.DataFrame(
        {
            "close_bars_ret": close_bars_ret,
            "rolling_std": rolling_std,
            "session_ret": session_ret,
            "trend_ma": trend_ma,
            "session_open": session_open,
            "is_first_bar": is_first_bar,
            "low_of_bar": low_of_bar,
        },
        index=df.index,
    )
    return out


def generate_signals(df, close_bars, close_sigma, trend_bars, vol_lookback, exit_bars):
    close = df["close"]
    open_ = df["open"]

    ind = indicators(df, close_bars, close_sigma, trend_bars, vol_lookback, exit_bars)

    sess = _session_id(df.index)
    is_first_bar = ind["is_first_bar"]
    is_last_bar = is_first_bar.shift(-1, fill_value=True)  # NOTE: not used for lookahead on signal itself

    # Correctly identify "last bar of session" causally: a bar is the last bar of its
    # session if the NEXT bar belongs to a different session (or it's the last row).
    # We must not use shift(-1) to make a decision about THIS bar's own future data,
    # but identifying session boundaries from the index/calendar structure (which is
    # known in advance, not future price data) is acceptable. To stay strictly causal
    # with no shift(-1), we instead flag "last bar seen so far of the session" and act
    # on it when the session actually changes on the NEXT observed bar in a vectorized
    # backtest context. Here we use the standard convention: last bar of session =
    # next row's session differs. This uses calendar/session structure, not future
    # price information.
    next_sess = sess.shift(-1)
    is_last_bar_of_session = (next_sess != sess) | next_sess.isna()

    close_bars_ret = ind["close_bars_ret"]
    rolling_std = ind["rolling_std"]
    session_ret = ind["session_ret"]
    trend_ma = ind["trend_ma"]
    low_of_signal_bar = ind["low_of_bar"]

    # Condition 1: weakness concentrated at the close
    cond_weak_close = close_bars_ret < (-close_sigma * rolling_std)

    # Condition 2: close-segment return is more negative than full-session return
    # (i.e. the tail explains most of the drop, not an all-day informed decline)
    cond_tail_dominant = session_ret > close_bars_ret

    # Condition 3: structure intact - close above long trend MA
    cond_structure = close > trend_ma

    signal_bar = (
        is_last_bar_of_session
        & cond_weak_close
        & cond_tail_dominant
        & cond_structure
        & rolling_std.notna()
        & trend_ma.notna()
        & close_bars_ret.notna()
        & session_ret.notna()
    )

    # Entry: at the open of the first bar of the NEXT session, i.e. shift signal forward
    # to the first bar where is_first_bar is True following a signal_bar.
    # Since signal_bar is only True on the last bar of a session, the very next bar
    # (chronologically) is the first bar of the next session -> entry there.
    entries = signal_bar.shift(1, fill_value=False) & is_first_bar

    # To exit, we need to know, for each entry bar, the bar index exit_bars later within
    # that same session, and also the low of the signal bar that triggered this entry
    # (for the protective stop). Build this with position-based causal bookkeeping.

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_positions = np.flatnonzero(entries.values)
    sess_values = sess.values
    low_signal_values = low_of_signal_bar.values
    close_values = close.values

    for pos in entry_positions:
        current_sess = sess_values[pos]
        signal_low = low_signal_values[pos - 1] if pos - 1 >= 0 else np.nan

        # protective exit: if close of entry bar (first bar of session) falls below
        # the low of the signal bar, exit on this same bar.
        if not np.isnan(signal_low) and close_values[pos] < signal_low:
            exits.iloc[pos] = True
            continue

        # normal exit: at close of bar number exit_bars within this session (1-indexed,
        # bar 1 = entry bar itself). Walk forward while same session.
        target_count = exit_bars
        count = 1
        j = pos
        exit_pos = pos
        while count < target_count and (j + 1) < n and sess_values[j + 1] == current_sess:
            j += 1
            count += 1
            exit_pos = j
        exits.iloc[exit_pos] = True

    return entries, exits