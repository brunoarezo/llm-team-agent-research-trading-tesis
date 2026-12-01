import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (14, 19, "int"),
    "umbral_retorno": (0.0005, 0.01, "float"),
    "hold_bars": (1, 6, "int"),
    "stop_atr": (0.5, 4.0, "float"),
    "atr_n": (5, 30, "int"),
}


def _session_date(index):
    return pd.Series(index.date, index=index)


def _first_close_of_session(df):
    ses = _session_date(df.index)
    grp = df.groupby(ses)["close"]
    first_close = grp.transform("first")
    return first_close


def _atr(df, atr_n):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()
    return atr


def indicators(df, hora_entrada, umbral_retorno, hold_bars, stop_atr, atr_n):
    first_close = _first_close_of_session(df)
    session_return = df["close"] / first_close - 1.0
    atr = _atr(df, atr_n)
    is_entry_hour = (df.index.hour == hora_entrada)

    out = pd.DataFrame(index=df.index)
    out["session_return"] = session_return
    out["first_close"] = first_close
    out["atr"] = atr
    out["is_entry_hour"] = is_entry_hour.astype(int)
    return out


def generate_signals(df, hora_entrada, umbral_retorno, hold_bars, stop_atr, atr_n):
    ind = indicators(df, hora_entrada, umbral_retorno, hold_bars, stop_atr, atr_n)
    session_return = ind["session_return"]
    atr = ind["atr"]
    is_entry_hour = ind["is_entry_hour"].astype(bool)

    ses = _session_date(df.index)
    n = len(df)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    raw_entry_cond = is_entry_hour & (session_return > umbral_retorno) & atr.notna()

    entry_taken_for_session = {}
    in_position = False
    entry_price = None
    entry_atr = None
    bars_held = 0
    current_session = None

    close = df["close"].values
    low = df["low"].values
    ses_vals = ses.values
    raw_entry = raw_entry_cond.values
    atr_vals = atr.values

    for i in range(n):
        day = ses_vals[i]
        if current_session is None or day != current_session:
            # new session: force close open position at day boundary (safety),
            # though normal exit logic should have closed it same-day already.
            if in_position:
                exits.iloc[i - 1] = True if i > 0 else exits.iloc[i - 1]
                in_position = False
                entry_price = None
                entry_atr = None
                bars_held = 0
            current_session = day
            entry_taken_for_session[day] = False

        if in_position:
            bars_held += 1
            stop_level = entry_price - stop_atr * entry_atr
            hit_stop = low[i] < stop_level
            time_exit = bars_held >= hold_bars
            if hit_stop or time_exit:
                exits.iloc[i] = True
                in_position = False
                entry_price = None
                entry_atr = None
                bars_held = 0
            continue

        if (not entry_taken_for_session.get(day, False)) and raw_entry[i]:
            entries.iloc[i] = True
            entry_taken_for_session[day] = True
            in_position = True
            entry_price = close[i]
            entry_atr = atr_vals[i]
            bars_held = 0

    # safety: if still in position at the very end, close on last bar
    if in_position:
        exits.iloc[-1] = True

    return entries, exits