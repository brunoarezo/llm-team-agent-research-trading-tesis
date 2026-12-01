import pandas as pd
import numpy as np

PARAM_SPACE = {
    "gap_atr_min": (0.2, 1.5, "float"),
    "confirm_bars": (1, 3, "int"),
    "hold_bars": (1, 6, "int"),
    "atr_len": (5, 50, "int"),
}


def _session_id(index):
    return pd.Series(index.date, index=index)


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, gap_atr_min, confirm_bars, hold_bars, atr_len):
    session = _session_id(df.index)

    is_first_bar = session.ne(session.shift(1))
    is_first_bar.iloc[0] = True

    session_open = df["open"].where(is_first_bar).groupby(session).ffill()

    prev_session_close = df["close"].shift(1).where(is_first_bar)
    prev_session_close = prev_session_close.groupby(session).ffill()

    gap = session_open / prev_session_close - 1.0

    tr = _true_range(df)
    atr = tr.rolling(window=atr_len, min_periods=atr_len).mean()
    atr_pct = atr / df["close"].shift(1)

    bar_num = df.groupby(session).cumcount() + 1

    first_bar_low = df["low"].where(is_first_bar).groupby(session).ffill()

    out = pd.DataFrame(index=df.index)
    out["session"] = session
    out["gap"] = gap
    out["atr_pct"] = atr_pct
    out["gap_threshold"] = -gap_atr_min * atr_pct
    out["bar_num"] = bar_num
    out["first_bar_low"] = first_bar_low
    out["is_first_bar"] = is_first_bar
    out["low"] = df["low"]
    out["close"] = df["close"]
    return out


def generate_signals(df, gap_atr_min, confirm_bars, hold_bars, atr_len):
    ind = indicators(df, gap_atr_min, confirm_bars, hold_bars, atr_len)

    session = ind["session"]
    bar_num = ind["bar_num"]

    gap_ok = ind["gap"] <= ind["gap_threshold"]

    not_breached = ind["low"] >= ind["first_bar_low"]

    entry_bar = (bar_num == confirm_bars) & gap_ok.fillna(False) & not_breached.fillna(False) & ind["atr_pct"].notna()

    entries = entry_bar.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_positions = np.flatnonzero(entries.to_numpy())
    session_values = session.to_numpy()
    idx_array = np.arange(n)

    for pos in entry_positions:
        sess = session_values[pos]
        target_pos = pos + hold_bars

        last_in_session_pos = pos
        for j in range(pos, n):
            if session_values[j] == sess:
                last_in_session_pos = j
            else:
                break

        exit_pos = min(target_pos, last_in_session_pos)
        if exit_pos >= n:
            exit_pos = n - 1
        exits.iloc[exit_pos] = True

    return entries, exits