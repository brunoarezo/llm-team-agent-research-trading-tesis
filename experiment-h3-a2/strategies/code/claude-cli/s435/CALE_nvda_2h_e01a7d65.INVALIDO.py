import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_dow": (0, 4, "int"),
    "hold_bars": (1, 2, "int"),
    "sma_len": (0, 100, "int"),
}


def _session_bar_positions(df):
    """Posición de cada barra dentro de su sesión diaria (0 = primera del día)."""
    day = pd.Series(df.index.date, index=df.index)
    pos = day.groupby(day).cumcount()
    return pos, day


def indicators(df, entry_dow, hold_bars, sma_len):
    close = df["close"]

    pos, day = _session_bar_positions(df)
    day_groups = pd.Series(df.index.date, index=df.index)
    bars_per_day = day_groups.groupby(day_groups).transform("count")
    is_last_bar = (pos == (bars_per_day - 1))

    dow = pd.Series(df.index.dayofweek, index=df.index)

    if sma_len and sma_len > 0:
        sma = close.rolling(window=sma_len, min_periods=sma_len).mean()
    else:
        sma = pd.Series(np.nan, index=df.index)

    above_sma = close > sma if sma_len and sma_len > 0 else pd.Series(True, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["close"] = close
    out["sma"] = sma
    out["is_last_bar_of_session"] = is_last_bar.astype(int)
    out["dow"] = dow
    out["above_sma"] = above_sma.astype(int)
    out["bar_pos_in_session"] = pos
    return out


def generate_signals(df, entry_dow, hold_bars, sma_len):
    close = df["close"]
    n = len(df)

    pos, day = _session_bar_positions(df)
    day_groups = pd.Series(df.index.date, index=df.index)
    bars_per_day = day_groups.groupby(day_groups).transform("count")
    is_last_bar = (pos == (bars_per_day - 1))

    dow = pd.Series(df.index.dayofweek, index=df.index)
    dow_ok = dow.isin(list(entry_dow))

    if sma_len and sma_len > 0:
        sma = close.rolling(window=sma_len, min_periods=sma_len).mean()
        above_sma = close > sma
    else:
        above_sma = pd.Series(True, index=df.index)

    entries = is_last_bar & dow_ok & above_sma

    # Salida: hold_bars barras después de que una posición entró. Una entrada en la
    # última barra de la sesión día D debe cerrar en la barra número `hold_bars`
    # de la sesión siguiente (barra 0 = apertura siguiente, hold_bars=1 -> esa barra).
    exits = pd.Series(False, index=df.index)
    entry_idx = np.flatnonzero(entries.to_numpy())
    pos_arr = pos.to_numpy()
    n_arr = len(df)

    for i in entry_idx:
        # buscar hacia adelante el bar cuya posición en su sesión == hold_bars - 1
        target_pos = hold_bars - 1
        j = i + 1
        found = -1
        # la siguiente sesión empieza en pos==0; buscamos la barra en pos==target_pos
        # dentro de esa sesión siguiente (o posterior si hold_bars excede la sesión)
        while j < n_arr:
            if pos_arr[j] == target_pos:
                found = j
                break
            j += 1
        if found == -1:
            found = n_arr - 1
        exits.iloc[found] = True

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits