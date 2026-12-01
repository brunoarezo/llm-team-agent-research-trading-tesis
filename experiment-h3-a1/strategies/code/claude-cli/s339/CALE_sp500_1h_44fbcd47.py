import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_len": (10, 60, "int"),
    "hora_entrada": (9, 12, "int"),
    "hold_bars": (2, 5, "int"),
    "dia1": (0, 4, "int"),
    "dia2": (0, 4, "int"),
}


def indicators(df, ma_len, hora_entrada, hold_bars, dia1, dia2):
    ma = df["close"].rolling(ma_len).mean()
    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["close_above_ma"] = (df["close"] > ma).astype(float)
    out["hour"] = df.index.hour
    out["dayofweek"] = df.index.dayofweek
    return out


def generate_signals(df, ma_len, hora_entrada, hold_bars, dia1, dia2):
    n = len(df)
    idx = df.index

    ma = df["close"].rolling(ma_len).mean()
    prev_close = df["close"].shift(1)
    prev_ma = ma.shift(1)
    trend_ok = prev_close > prev_ma

    dias_activos = {int(dia1), int(dia2)}
    dow = pd.Series(idx.dayofweek, index=idx)
    hour = pd.Series(idx.hour, index=idx)

    is_active_day = dow.isin(dias_activos)
    is_entry_hour = hour == int(hora_entrada)

    entries = (is_active_day & is_entry_hour & trend_ok).fillna(False)
    entries = entries.astype(bool)

    # date grouping to enforce max one entry per day and session-bound exits
    dates = pd.Series(idx.date, index=idx)

    exits = pd.Series(False, index=idx)

    entry_positions = np.flatnonzero(entries.values)
    date_arr = dates.values

    for pos in entry_positions:
        current_date = date_arr[pos]
        # find last bar index within same session/day
        exit_pos = pos + int(hold_bars)
        # clamp to last bar of same day
        max_pos = pos
        j = pos
        while j + 1 < n and date_arr[j + 1] == current_date:
            j += 1
        max_pos = j

        if exit_pos > max_pos:
            exit_pos = max_pos

        exits.iloc[exit_pos] = True

    return entries, exits