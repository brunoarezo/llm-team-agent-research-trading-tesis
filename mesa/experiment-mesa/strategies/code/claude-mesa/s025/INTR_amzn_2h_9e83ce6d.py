import pandas as pd
import numpy as np

PARAM_SPACE = {
    "buf_atr": (0.2, 0.8, "float"),
    "stop_atr": (0.8, 2.0, "float"),
}


def _atr14(df):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(window=14, min_periods=14).mean()


def indicators(df, buf_atr, stop_atr):
    idx = df.index
    hour = idx.hour

    atr = _atr14(df)

    low_16 = df["low"].where(hour == 16)
    low_18 = df["low"].where(hour == 18)
    low_20 = df["low"].where(hour == 20)

    session_date = pd.Series(idx.date, index=idx)

    df_low16 = low_16.groupby(session_date).transform("first")
    df_low18 = low_18.groupby(session_date).transform("first")
    df_low20 = low_20.groupby(session_date).transform("first")

    sess_low = pd.concat([df_low16, df_low18, df_low20], axis=1).min(axis=1)

    prev_session_low = pd.Series(sess_low.values, index=idx).groupby(session_date).transform("first")
    prev_session_low = prev_session_low.groupby(session_date.shift(0)).shift(0)

    unique_dates = pd.Series(session_date.unique())
    date_to_low = {}
    sess_low_by_date = sess_low.groupby(session_date).first()
    sorted_dates = sorted(sess_low_by_date.index)
    prev_low_map = {}
    prev_val = np.nan
    for d in sorted_dates:
        prev_low_map[d] = prev_val
        val = sess_low_by_date.loc[d]
        if pd.notna(val):
            prev_val = val

    p_low = session_date.map(prev_low_map)
    p_low = pd.Series(p_low.values, index=idx)

    threshold = p_low + buf_atr * atr
    stop_level = p_low - stop_atr * atr

    bar_low_16 = df["low"].where(hour == 16)
    low16_by_date = bar_low_16.groupby(session_date).transform("first")

    close_16 = df["close"].where(hour == 16)
    close16_by_date = close_16.groupby(session_date).transform("first")

    out = pd.DataFrame(index=idx)
    out["atr"] = atr
    out["p_low"] = p_low
    out["threshold"] = threshold
    out["stop_level"] = stop_level
    out["low16_sess"] = low16_by_date
    out["close16_sess"] = close16_by_date
    out["hour"] = hour
    return out


def generate_signals(df, buf_atr, stop_atr):
    ind = indicators(df, buf_atr, stop_atr)
    idx = df.index
    hour = ind["hour"]
    session_date = pd.Series(idx.date, index=idx)

    p_low = ind["p_low"]
    threshold = ind["threshold"]
    stop_level = ind["stop_level"]
    low16_sess = ind["low16_sess"]
    close16_sess = ind["close16_sess"]

    swept = low16_sess < p_low

    entries = pd.Series(False, index=idx)
    exits = pd.Series(False, index=idx)

    entered_sessions = set()

    cond16 = (hour == 16) & swept & (df["close"] > threshold) & p_low.notna()
    entries = entries | cond16

    for d in session_date[cond16].unique():
        entered_sessions.add(d)

    is_hour18 = hour == 18
    already_entered_16 = session_date.map(
        lambda d: d in entered_sessions
    )
    cond18 = (
        is_hour18
        & swept
        & (~already_entered_16)
        & (df["close"] > threshold)
        & p_low.notna()
    )
    entries = entries | cond18

    exits_hour20 = hour == 20

    stop_hit = df["close"] < stop_level

    exits = exits_hour20 | (stop_hit & p_low.notna())

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits