import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "r": (0.1, 1.0, "float"),
    "k": (1, 4, "int"),
    "h": (4, 12, "int"),
    "stop_atr": (0.5, 3.0, "float"),
}


def _session_id(index):
    return index.normalize()


def _session_bar_num(df):
    sess = _session_id(df.index)
    return sess, df.groupby(sess).cumcount()


def _session_open_close(df, sess):
    # Primer open y último close de cada sesion, propagados a cada barra (sin mirar al futuro)
    first_open = df.groupby(sess)["open"].transform("first")
    # close de la sesion anterior: ultimo close observado, shift por sesion
    sess_last_close = df.groupby(sess)["close"].transform("last")
    # Para obtener "cierre de la sesion anterior" sin usar datos futuros dentro de la sesion
    # armamos una serie por sesion (un valor por sesion) y la desplazamos una sesion.
    daily_last_close = df["close"].groupby(sess).last()
    daily_first_open = df["open"].groupby(sess).first()
    prev_close = daily_last_close.shift(1)
    prev_open = daily_first_open  # no se usa directamente, se mantiene por claridad
    prev_close_map = sess.map(prev_close)
    return first_open, prev_close_map


def _atr(df, period=14):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low).abs(),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(period, min_periods=period).mean()
    return atr


def indicators(df, r, k, h, stop_atr):
    sess, bar_num = _session_bar_num(df)
    first_open, prev_close = _session_open_close(df, sess)

    # Retorno de la sesion anterior completa (close_prev/open_prev - 1), mapeado por sesion
    daily_open = df["open"].groupby(sess).first()
    daily_close = df["close"].groupby(sess).last()
    prev_session_ret = ((daily_close - daily_open) / daily_open * 100.0).shift(1)
    prev_session_ret_map = sess.map(prev_session_ret)

    today_open_leq_prev_close = (first_open <= prev_close).astype(float)
    weak_prev_close = (prev_session_ret_map <= -r).astype(float)

    atr14 = _atr(df, 14)

    out = pd.DataFrame(index=df.index)
    out["bar_num"] = bar_num
    out["prev_session_ret_pct"] = prev_session_ret_map
    out["today_open"] = first_open
    out["prev_close"] = prev_close
    out["weak_prev_close"] = weak_prev_close
    out["gap_not_up"] = today_open_leq_prev_close
    out["atr14"] = atr14
    return out


def generate_signals(df, r, k, h, stop_atr):
    ind = indicators(df, r, k, h, stop_atr)
    sess, bar_num = _session_bar_num(df)

    entry_condition = (
        (ind["bar_num"] == k)
        & (ind["weak_prev_close"] == 1.0)
        & (ind["gap_not_up"] == 1.0)
        & ind["prev_session_ret_pct"].notna()
    )

    entries = entry_condition.fillna(False)
    entries = entries.reindex(df.index).fillna(False).astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    close = df["close"].values
    high = df["high"].values
    low = df["low"].values
    atr_vals = ind["atr14"].values
    sess_arr = sess.values
    entry_idx = np.where(entries.values)[0]

    for i in entry_idx:
        entry_price = close[i]
        atr_i = atr_vals[i]
        stop_level = entry_price - stop_atr * atr_i if not math.isnan(atr_i) else -np.inf
        current_sess = sess_arr[i]
        target_exit = min(i + h, n - 1)

        exit_pos = None
        for j in range(i + 1, n + 1):
            if j >= n:
                exit_pos = n - 1
                break
            # fin de sesion: si la barra j ya no pertenece a la sesion de entrada,
            # forzar salida en la ultima barra de esa sesion (j-1)
            if sess_arr[j] != current_sess:
                exit_pos = j - 1
                break
            # stop intradia: se evalua con el low de la barra j (barra ya cerrada)
            if low[j] <= stop_level:
                exit_pos = j
                break
            if j >= target_exit:
                exit_pos = j
                break

        if exit_pos is None:
            exit_pos = min(target_exit, n - 1)

        exits.iloc[exit_pos] = True

    return entries, exits