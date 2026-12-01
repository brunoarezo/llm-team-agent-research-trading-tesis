import numpy as np
import pandas as pd

PARAM_SPACE = {
    "umbral_sigma": (0.5, 3.0, "float"),
    "n_vol": (10, 60, "int"),
    "ma_len": (10, 100, "int"),
    "hold_bars": (1, 6, "int"),
    "bars_per_session": (5, 9, "int"),
}


def _session_id(df, bars_per_session):
    return np.arange(len(df)) // bars_per_session


def indicators(df, umbral_sigma, n_vol, ma_len, hold_bars, bars_per_session):
    close = df["close"]
    open_ = df["open"]

    ret_bar = close.pct_change()
    vol_hourly = ret_bar.rolling(n_vol, min_periods=n_vol).std()
    ma = close.rolling(ma_len, min_periods=ma_len).mean()

    session = pd.Series(_session_id(df, bars_per_session), index=df.index)
    is_last_bar = session != session.shift(-1)
    is_last_bar = is_last_bar.fillna(False)
    # correct without lookahead: recompute using forward info is not allowed,
    # so derive "last bar of session" purely from position within session.
    pos_in_session = np.arange(len(df)) % bars_per_session
    is_last_bar = pd.Series(pos_in_session == (bars_per_session - 1), index=df.index)
    is_first_bar = pd.Series(pos_in_session == 0, index=df.index)

    session_open = open_.where(is_first_bar).groupby(session).ffill()

    last_bar_ret = ret_bar.where(is_last_bar)
    rest_of_session_ret = (close / session_open) - 1.0

    out = pd.DataFrame(index=df.index)
    out["ret_bar"] = ret_bar
    out["vol_hourly"] = vol_hourly
    out["ma"] = ma
    out["is_last_bar"] = is_last_bar
    out["is_first_bar"] = is_first_bar
    out["session_open"] = session_open
    out["last_bar_ret"] = last_bar_ret
    out["rest_of_session_ret"] = rest_of_session_ret
    out["pos_in_session"] = pos_in_session
    out["session_id"] = session
    return out


def generate_signals(df, umbral_sigma, n_vol, ma_len, hold_bars, bars_per_session):
    ind = indicators(df, umbral_sigma, n_vol, ma_len, hold_bars, bars_per_session)
    close = df["close"]

    is_last_bar = ind["is_last_bar"]
    trend_ok = close > ind["ma"]

    # retorno del resto de la sesion previo a la ultima barra:
    # (close al inicio de la ultima barra / session_open) - 1
    prev_close = close.shift(1)
    rest_ret_before_last = (prev_close / ind["session_open"]) - 1.0

    shock = ind["ret_bar"] < (-umbral_sigma * ind["vol_hourly"])

    entry_condition = (
        is_last_bar
        & shock
        & (rest_ret_before_last >= 0)
        & trend_ok
        & ind["vol_hourly"].notna()
        & ind["ma"].notna()
    )

    entries = entry_condition.fillna(False)

    n = len(df)
    pos_in_session = ind["pos_in_session"].values
    session_id = ind["session_id"].values
    entries_arr = entries.values

    exits_arr = np.zeros(n, dtype=bool)

    entry_idx = np.where(entries_arr)[0]
    for idx in entry_idx:
        cur_session = session_id[idx]
        target_session = cur_session + 1
        # buscar barra de salida programada: hold_bars-esima barra (0-indexada
        # desde apertura) de la sesion siguiente
        target_pos = np.where(
            (session_id == target_session) & (pos_in_session == hold_bars)
        )[0]
        if len(target_pos) > 0:
            exits_arr[target_pos[0]] = True
        else:
            # fallback: salida forzada al ultimo bar de la sesion siguiente
            last_of_next = np.where(
                (session_id == target_session)
                & (pos_in_session == bars_per_session - 1)
            )[0]
            if len(last_of_next) > 0:
                exits_arr[last_of_next[0]] = True

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits