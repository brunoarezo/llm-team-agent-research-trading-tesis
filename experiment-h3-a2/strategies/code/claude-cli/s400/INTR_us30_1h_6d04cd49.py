import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (15, 21, "int"),
    "umbral_retorno": (-0.008, 0.003, "float"),
    "hold_bars": (1, 4, "int"),
}


def indicators(df, hora_entrada, umbral_retorno, hold_bars):
    hour = df.index.hour
    close = df["close"]

    session_date = df.index.normalize()
    is_us_session = (hour >= 13) & (hour <= 20)
    session_key = session_date.where(is_us_session, pd.NaT)

    session_open = close.groupby(session_key).transform("first")
    session_open = session_open.where(is_us_session)

    cum_ret_raw = (close / session_open) - 1.0
    cum_ret_prev = cum_ret_raw.shift(1)

    out = pd.DataFrame(index=df.index)
    out["hour"] = hour
    out["session_cum_ret_prev"] = cum_ret_prev
    out["is_entry_hour"] = (hour == hora_entrada).astype(float)
    return out


def generate_signals(df, hora_entrada, umbral_retorno, hold_bars):
    ind = indicators(df, hora_entrada, umbral_retorno, hold_bars)

    hour = ind["hour"]
    cum_ret_prev = ind["session_cum_ret_prev"]

    entries = (hour == hora_entrada) & (cum_ret_prev <= umbral_retorno)
    entries = entries.fillna(False)

    exits = pd.Series(False, index=df.index)
    entry_positions = np.flatnonzero(entries.to_numpy())
    n = len(df)
    for pos in entry_positions:
        exit_pos = pos + hold_bars
        if exit_pos < n:
            exits.iloc[exit_pos] = True
        else:
            exits.iloc[n - 1] = True

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits