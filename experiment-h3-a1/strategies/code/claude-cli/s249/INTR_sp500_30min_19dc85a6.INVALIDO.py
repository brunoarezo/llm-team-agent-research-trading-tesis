import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_bars": (2, 8, "int"),
    "trend_n": (10, 60, "int"),
    "drop_max": (0.5, 4.0, "float"),
    "atr_n": (7, 28, "int"),
    "s": (0.5, 4.0, "float"),
}


def _atr(df, atr_n):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(atr_n, min_periods=atr_n).mean()


def _session_id(idx):
    return pd.Series(idx.date, index=idx)


def indicators(df, entry_bars, trend_n, drop_max, atr_n, s):
    session = _session_id(df.index)

    session_open = df.groupby(session)["open"].transform("first")
    bar_pos = df.groupby(session).cumcount()
    bars_per_session = df.groupby(session)["open"].transform("count")
    bars_to_close = bars_per_session - bar_pos - 1

    trend_sma = df["close"].rolling(trend_n, min_periods=trend_n).mean()
    atr = _atr(df, atr_n)

    intraday_drop = session_open - df["close"]

    out = pd.DataFrame(index=df.index)
    out["session_open"] = session_open
    out["bars_to_close"] = bars_to_close
    out["trend_sma"] = trend_sma
    out["atr"] = atr
    out["intraday_drop"] = intraday_drop
    out["drop_threshold"] = drop_max * atr
    out["is_pullback"] = df["close"] < session_open
    out["is_uptrend"] = df["close"] > trend_sma
    out["is_not_shock"] = intraday_drop <= (drop_max * atr)
    out["is_entry_bar"] = bars_to_close == entry_bars
    out["is_last_bar"] = bars_to_close == 0
    return out


def generate_signals(df, entry_bars, trend_n, drop_max, atr_n, s):
    ind = indicators(df, entry_bars, trend_n, drop_max, atr_n, s)
    session = _session_id(df.index)

    entry_condition = (
        ind["is_entry_bar"]
        & ind["is_pullback"]
        & ind["is_uptrend"]
        & ind["is_not_shock"]
        & ind["trend_sma"].notna()
        & ind["atr"].notna()
    )

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    already_entered = pd.Series(False, index=df.index).groupby(session).transform("any")
    # one entry per session: mark first True per session among entry_condition
    entry_cum = entry_condition.groupby(session).cumsum()
    first_entry_in_session = entry_condition & (entry_cum == 1)

    entries = first_entry_in_session

    # Stop-loss and end-of-session exit, tracked sequentially per session
    entry_price = np.nan
    in_position = False
    stop_level = np.nan

    entries_arr = entries.to_numpy()
    is_last_bar_arr = ind["is_last_bar"].to_numpy()
    close_arr = df["close"].to_numpy()
    atr_arr = ind["atr"].to_numpy()
    session_arr = session.to_numpy()
    exits_arr = np.zeros(len(df), dtype=bool)

    current_session = None
    for i in range(len(df)):
        if session_arr[i] != current_session:
            current_session = session_arr[i]
            if in_position:
                # session changed without explicit exit (shouldn't normally happen) -> force exit flag lost
                in_position = False

        if in_position:
            if close_arr[i] < stop_level:
                exits_arr[i] = True
                in_position = False
            elif is_last_bar_arr[i]:
                exits_arr[i] = True
                in_position = False

        if entries_arr[i] and not in_position:
            in_position = True
            entry_price = close_arr[i]
            stop_level = entry_price - s * atr_arr[i]

    exits = pd.Series(exits_arr, index=df.index)

    return entries.fillna(False), exits.fillna(False)