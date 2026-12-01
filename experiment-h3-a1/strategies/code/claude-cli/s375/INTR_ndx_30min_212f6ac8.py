import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_entrada": (11, 13, "int"),
    "r_min": (0.3, 2.5, "float"),
    "n_atr": (5, 30, "int"),
    "n_hist": (10, 60, "int"),
    "hold_bars": (2, 12, "int"),
}


def _session_id(index):
    return index.normalize()


def indicators(df, hora_entrada, r_min, n_atr, n_hist, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    sess = _session_id(df.index)
    hour = df.index.hour

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=n_atr, min_periods=n_atr).mean()

    first_close_of_session = close.groupby(sess).transform("first")
    # retorno acumulado desde la primera barra de la sesion hasta la barra
    # inmediatamente anterior (ya cerrada): se usa close.shift(1) y el
    # "first" de la sesion calculado solo con barras pasadas (groupby
    # transform sobre close, que ya esta disponible en el momento t porque
    # close[t] es el cierre de la barra actual, y first_close es el cierre
    # de la primera barra de esa misma sesion, siempre <= t).
    prev_close_shifted = close.shift(1)
    ret_acum = (prev_close_shifted - first_close_of_session) / first_close_of_session

    atr_frac = atr / first_close_of_session
    ret_acum_atr = ret_acum / atr_frac.replace(0, np.nan)

    prev_tick_vol = volume.shift(1)

    def _median_same_hour(s, hour_arr, n_hist_):
        vals = s.values
        hours = hour_arr
        n = len(vals)
        out = np.full(n, np.nan)
        # para cada hora del dia, mantenemos la lista de valores pasados
        buckets = {}
        for i in range(n):
            h = hours[i]
            buf = buckets.get(h)
            if buf is not None and len(buf) > 0:
                window = buf[-n_hist_:]
                out[i] = np.median(window)
            if not np.isnan(vals[i]):
                if buf is None:
                    buf = []
                    buckets[h] = buf
                buf.append(vals[i])
        return out

    median_vol_same_hour = pd.Series(
        _median_same_hour(prev_tick_vol, hour, n_hist), index=df.index
    )

    session_low_so_far = low.groupby(sess).cummin().shift(1)

    out = pd.DataFrame(
        {
            "ret_acum_atr": ret_acum_atr,
            "prev_tick_vol": prev_tick_vol,
            "median_vol_same_hour": median_vol_same_hour,
            "session_low_so_far": session_low_so_far,
            "hour": hour,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_entrada, r_min, n_atr, n_hist, hold_bars):
    ind = indicators(df, hora_entrada, r_min, n_atr, n_hist, hold_bars)

    close = df["close"]
    low = df["low"]
    sess = _session_id(df.index)
    hour = df.index.hour

    is_entry_hour = hour == hora_entrada
    weak_start = ind["ret_acum_atr"] < -r_min
    low_depth_activity = ind["prev_tick_vol"] < ind["median_vol_same_hour"]

    valid = (
        ind["ret_acum_atr"].notna()
        & ind["prev_tick_vol"].notna()
        & ind["median_vol_same_hour"].notna()
    )

    entries = is_entry_hour & weak_start & low_depth_activity & valid
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    sess_values = sess.values
    entry_idx = np.where(entries.values)[0]

    entry_stop_low = {}
    for i in entry_idx:
        entry_stop_low[i] = ind["session_low_so_far"].iloc[i]

    exit_flags = np.zeros(n, dtype=bool)
    for i in entry_idx:
        current_sess = sess_values[i]
        stop_low = entry_stop_low[i]
        target_j = min(i + hold_bars, n - 1)
        # recorta al final de la sesion vigente
        j = i + 1
        exited = False
        while j < n and sess_values[j] == current_sess:
            if j >= target_j:
                exit_flags[j] = True
                exited = True
                break
            if not np.isnan(stop_low) and close.iloc[j] < stop_low:
                exit_flags[j] = True
                exited = True
                break
            j += 1
        if not exited:
            # j salio de la sesion o llego al final del df: cerrar en la
            # ultima barra valida de la sesion de entrada
            k = j - 1
            if k < i + 1:
                k = min(i + 1, n - 1)
            exit_flags[k] = True

    exits = pd.Series(exit_flags, index=df.index)

    return entries, exits