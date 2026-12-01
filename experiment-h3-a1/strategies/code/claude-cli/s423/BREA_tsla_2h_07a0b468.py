import pandas as pd
import numpy as np

PARAM_SPACE = {
    "gap_atr": (0.1, 1.5, "float"),
    "atr_window": (10, 80, "int"),
    "close_frac": (0.3, 0.9, "float"),
    "hold_bars": (1, 4, "int"),
}


def _session_id(index):
    return pd.Series(index.date, index=index)


def indicators(df, gap_atr, atr_window, close_frac, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(window=atr_window, min_periods=atr_window).mean().shift(1)

    sess = _session_id(df.index)
    is_first_bar = sess != sess.shift(1)

    prev_session_close = close.where(is_first_bar.shift(-1).fillna(False).astype(bool))
    last_close_prev_session = close.shift(1).where(is_first_bar, np.nan)
    last_close_prev_session = last_close_prev_session.ffill().where(is_first_bar, np.nan)

    gap = (open_ - last_close_prev_session)
    gap_threshold = gap_atr * atr

    bar_range = (high - low)
    close_position = (close - low) / bar_range.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["is_first_bar"] = is_first_bar
    out["gap"] = gap
    out["gap_threshold"] = gap_threshold
    out["close_position"] = close_position
    out["session_id"] = sess
    return out


def generate_signals(df, gap_atr, atr_window, close_frac, hold_bars):
    ind = indicators(df, gap_atr, atr_window, close_frac, hold_bars)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    is_first_bar = ind["is_first_bar"]
    gap_ok = ind["gap"] >= ind["gap_threshold"]
    close_ok = ind["close_position"] > close_frac
    valid_atr = ind["atr"].notna()

    entry_mask = is_first_bar & gap_ok & close_ok & valid_atr
    entries = entry_mask

    sess = ind["session_id"]
    n = len(df)
    sess_values = sess.values
    entry_positions = np.where(entry_mask.values)[0]

    exit_positions = set()
    for pos in entry_positions:
        session = sess_values[pos]
        target = pos + hold_bars
        # cap at last bar of same session
        last_in_session = pos
        j = pos
        while j < n and sess_values[j] == session:
            last_in_session = j
            j += 1
        exit_pos = min(target, last_in_session)
        exit_positions.add(exit_pos)

    if exit_positions:
        exits.iloc[sorted(exit_positions)] = True

    return entries, exits