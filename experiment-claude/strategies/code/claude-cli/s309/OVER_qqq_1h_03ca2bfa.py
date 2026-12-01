import pandas as pd
import numpy as np

PARAM_SPACE = {
    "cierre_pct": (0.15, 0.5, "float"),
    "umbral_ret": (-0.02, 0.005, "float"),
    "min_rango_pct": (0.0, 0.02, "float"),
    "max_hold_bars": (3, 15, "int"),
}


def _session_id(index):
    return pd.Series(index.date, index=index)


def indicators(df, cierre_pct, umbral_ret, min_rango_pct, max_hold_bars):
    sess = _session_id(df.index)

    sess_open = df.groupby(sess)["open"].transform("first")
    run_high = df.groupby(sess)["high"].cummax()
    run_low = df.groupby(sess)["low"].cummin()
    sess_ret = (df["close"] - sess_open) / sess_open
    rango = run_high - run_low
    rango_pct = rango / sess_open

    umbral_close = run_low + cierre_pct * rango

    is_last_bar = sess.ne(sess.shift(-1) if False else sess).copy()
    # marca la última barra de cada sesión sin mirar al futuro:
    # usamos el hecho de que la próxima barra pertenece a otra sesión,
    # lo cual solo puede saberse al recibir esa barra siguiente; por eso
    # en generate_signals se opera con el cambio de sesión ya observado
    # (comparación con el valor previo, no con el futuro).
    bar_num_in_session = df.groupby(sess).cumcount()

    out = pd.DataFrame(index=df.index)
    out["sess_open"] = sess_open
    out["sess_high_running"] = run_high
    out["sess_low_running"] = run_low
    out["sess_ret_running"] = sess_ret
    out["rango_running"] = rango
    out["rango_pct_running"] = rango_pct
    out["umbral_close_running"] = umbral_close
    out["bar_num_in_session"] = bar_num_in_session
    return out


def generate_signals(df, cierre_pct, umbral_ret, min_rango_pct, max_hold_bars):
    ind = indicators(df, cierre_pct, umbral_ret, min_rango_pct, max_hold_bars)
    sess = _session_id(df.index)

    n = len(df)
    next_sess_diff = np.zeros(n, dtype=bool)
    sess_vals = sess.values
    if n > 1:
        next_sess_diff[:-1] = sess_vals[:-1] != sess_vals[1:]
    next_sess_diff[-1] = True
    is_last_bar_of_session = pd.Series(next_sess_diff, index=df.index)

    weak_close = df["close"] <= ind["umbral_close_running"]
    weak_return = ind["sess_ret_running"] < umbral_ret
    enough_range = ind["rango_pct_running"] >= min_rango_pct

    entries = is_last_bar_of_session & weak_close & weak_return & enough_range
    entries = entries.fillna(False)

    exits = pd.Series(False, index=df.index)
    entry_positions = np.where(entries.values)[0]

    for pos in entry_positions:
        current_sess = sess_vals[pos]
        exit_pos = None
        for j in range(pos + 1, n):
            if sess_vals[j] != current_sess:
                exit_pos = j
                break
        if exit_pos is None:
            continue
        max_pos = min(exit_pos + max_hold_bars, n - 1)
        exits.iloc[max_pos] = True

    return entries, exits