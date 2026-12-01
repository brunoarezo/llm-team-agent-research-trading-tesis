import pandas as pd
import numpy as np

PARAM_SPACE = {
    "close_pctile": (0.10, 0.50, "float"),
    "trend_len": (10, 100, "int"),
    "hold_bars": (1, 5, "int"),
    "stop_atr": (1.0, 5.0, "float"),
}


def _session_id(index):
    return pd.Series(index.date, index=index)


def _session_stats(df):
    sess = _session_id(df.index)
    grp = df.groupby(sess)
    sess_high = grp["high"].transform("max")
    sess_low = grp["low"].transform("min")
    sess_count = grp["close"].transform("count")
    # position of each bar within its own session (1-based, in order of appearance)
    bar_pos_in_session = grp.cumcount() + 1
    is_last_bar = bar_pos_in_session == sess_count
    return sess, sess_high, sess_low, is_last_bar


def indicators(df, close_pctile, trend_len, hold_bars, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sess, sess_high, sess_low, is_last_bar = _session_stats(df)

    rango = (sess_high - sess_low).replace(0, np.nan)
    close_pos = (close - sess_low) / rango  # posicion relativa del cierre en el rango de la sesion (0=minimo,1=maximo)

    sma_trend = close.rolling(window=trend_len, min_periods=trend_len).mean()

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr14 = tr.rolling(window=14, min_periods=14).mean()

    out = pd.DataFrame(index=df.index)
    out["close_pos_in_session"] = close_pos
    out["sma_trend"] = sma_trend
    out["atr14"] = atr14
    out["is_last_bar_of_session"] = is_last_bar.astype(float)
    out["is_first_bar_of_session"] = (_session_id(df.index) != _session_id(df.index).shift(1)).astype(float)
    return out


def generate_signals(df, close_pctile, trend_len, hold_bars, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    n = len(df)

    ind = indicators(df, close_pctile, trend_len, hold_bars, stop_atr)
    close_pos = ind["close_pos_in_session"]
    sma_trend = ind["sma_trend"]
    atr14 = ind["atr14"]
    is_last_bar = ind["is_last_bar_of_session"] > 0.5

    sess_id = _session_id(df.index)
    is_first_bar = (sess_id != sess_id.shift(1))

    # Condicion de entrada: barra de cierre de sesion, cierre debil dentro del rango
    # de esa sesion, y por encima de la media de tendencia.
    weak_close = close_pos <= close_pctile
    trend_ok = close > sma_trend
    entry_trigger = is_last_bar & weak_close & trend_ok & sma_trend.notna() & close_pos.notna()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    pos_open = False
    entry_price = np.nan
    bars_held_in_new_sessions = 0
    sessions_seen_since_entry = 0

    close_vals = close.values
    high_vals = high.values
    low_vals = low.values
    atr_vals = atr14.values
    first_bar_vals = is_first_bar.values
    trigger_vals = entry_trigger.values

    for i in range(n):
        if pos_open:
            # contar sesiones nuevas transcurridas (a partir de la entrada)
            if first_bar_vals[i]:
                sessions_seen_since_entry += 1

            stop_level = entry_price - stop_atr * entry_atr
            hit_stop = low_vals[i] < stop_level

            # salida por tiempo: cuando llevamos 'hold_bars' barras dentro de
            # la(s) sesion(es) siguientes a la entrada
            time_exit = sessions_seen_since_entry >= 1 and bars_in_new_session >= hold_bars

            if hit_stop:
                exits[i] = True
                pos_open = False
            elif time_exit:
                exits[i] = True
                pos_open = False
            else:
                if sessions_seen_since_entry >= 1:
                    bars_in_new_session += 1
                continue

        if not pos_open and trigger_vals[i] and not np.isnan(atr_vals[i]):
            entries[i] = True
            pos_open = True
            entry_price = close_vals[i]
            entry_atr = atr_vals[i]
            sessions_seen_since_entry = 0
            bars_in_new_session = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits