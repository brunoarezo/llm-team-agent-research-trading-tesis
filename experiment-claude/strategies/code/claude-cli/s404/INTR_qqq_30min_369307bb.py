import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "open_close_pos": (0.15, 0.50, "float"),
    "range_mult": (0.7, 2.0, "float"),
    "hold_bars": (2, 10, "int"),
}

BARS_PER_SESSION = 13  # sesion regular de 6.5h en barras de 30min


def _session_id(index):
    return index.normalize()


def indicators(df, open_close_pos, range_mult, hold_bars):
    eps = 1e-9
    sess = _session_id(df.index)
    bar_num = df.groupby(sess).cumcount()

    bar_range = df["high"] - df["low"]
    ret1 = (df["close"] - df["open"]) / (df["open"] + eps)

    is_first_bar = bar_num == 0

    # valores de la primera barra de cada sesion, propagados a toda la sesion
    first_high = df["high"].where(is_first_bar)
    first_low = df["low"].where(is_first_bar)
    first_close = df["close"].where(is_first_bar)
    first_range = bar_range.where(is_first_bar)
    first_ret = ret1.where(is_first_bar)

    first_high_sess = first_high.groupby(sess).ffill()
    first_low_sess = first_low.groupby(sess).ffill()
    first_close_sess = first_close.groupby(sess).ffill()
    first_range_sess = first_range.groupby(sess).ffill()
    first_ret_sess = first_ret.groupby(sess).ffill()

    close_pos_in_range = (first_close_sess - first_low_sess) / (
        first_range_sess + eps
    )

    # media del rango de la primera barra de las ultimas 20 sesiones,
    # calculada solo con sesiones ya completadas (sin look-ahead)
    first_range_by_session = first_range.groupby(sess).first()
    avg_first_range_by_session = (
        first_range_by_session.shift(1).rolling(20, min_periods=5).mean()
    )
    avg_first_range_sess_level = avg_first_range_by_session.reindex(sess).values
    avg_first_range = pd.Series(avg_first_range_sess_level, index=df.index)

    bar_num_series = pd.Series(bar_num.values, index=df.index)

    out = pd.DataFrame(
        {
            "bar_num": bar_num_series,
            "first_high_sess": first_high_sess,
            "first_low_sess": first_low_sess,
            "close_pos_in_range": close_pos_in_range,
            "first_range_sess": first_range_sess,
            "avg_first_range": avg_first_range,
            "first_ret_sess": first_ret_sess,
        },
        index=df.index,
    )
    return out


def generate_signals(df, open_close_pos, range_mult, hold_bars):
    eps = 1e-9
    ind = indicators(df, open_close_pos, range_mult, hold_bars)
    sess = _session_id(df.index)

    bar_num = ind["bar_num"]
    is_second_bar = bar_num == 1

    cond_close_pos = ind["close_pos_in_range"] < open_close_pos
    cond_range = ind["first_range_sess"] > (range_mult * ind["avg_first_range"])
    cond_neg_ret = ind["first_ret_sess"] < 0

    entry_signal = (
        is_second_bar
        & cond_close_pos
        & cond_range
        & cond_neg_ret
        & ind["avg_first_range"].notna()
    )

    entries = entry_signal.fillna(False)

    # ultima barra de cada sesion (cierre obligatorio)
    session_bar_count = bar_num.groupby(sess).transform("count")
    is_last_bar = bar_num == (session_bar_count - 1)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_positions = np.flatnonzero(entries.values)
    sess_values = sess.values
    high_values = df["high"].values
    first_high_values = ind["first_high_sess"].values
    is_last_bar_values = is_last_bar.values

    for pos in entry_positions:
        cur_sess = sess_values[pos]
        exit_pos = None
        target_pos = pos + hold_bars
        j = pos + 1
        while j < n and sess_values[j] == cur_sess:
            # salida anticipada: supera el maximo de la primera barra
            if high_values[j] > first_high_values[j]:
                exit_pos = j
                break
            if j >= target_pos:
                exit_pos = j
                break
            if is_last_bar_values[j]:
                exit_pos = j
                break
            j += 1
        if exit_pos is None:
            # no se encontro salida dentro de la sesion (no deberia pasar
            # salvo que la entrada sea la ultima barra); forzamos la
            # ultima barra disponible de la sesion
            k = pos
            while k + 1 < n and sess_values[k + 1] == cur_sess:
                k += 1
            exit_pos = k
        exits.iloc[exit_pos] = True

    return entries, exits