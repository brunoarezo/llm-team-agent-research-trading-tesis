import numpy as np
import pandas as pd

PARAM_SPACE = {
    "lookback": (3, 15, "int"),
    "atr_len": (5, 30, "int"),
    "umbral": (0.5, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "mult_actividad": (0.8, 1.5, "float"),
}


def _session_id(index):
    return pd.Series(index.date, index=index)


def _true_range_rel(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            (df["high"] - df["low"]),
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr / df["close"]


def _norm_move(df, lookback, atr_len, sess):
    log_close = np.log(df["close"])
    ret = log_close - log_close.shift(lookback)

    first_bar_idx = sess.ne(sess.shift(1))
    bars_since_session_start = (~first_bar_idx).groupby(sess).cumsum()
    window_crosses_session = bars_since_session_start < lookback
    ret = ret.where(~window_crosses_session, np.nan)

    tr_rel = _true_range_rel(df)
    atr_rel = tr_rel.rolling(atr_len, min_periods=atr_len).mean()
    atr_rel_prev_session_safe = atr_rel.where(~window_crosses_session, np.nan)

    norm = ret / atr_rel_prev_session_safe.replace(0, np.nan)
    return norm, first_bar_idx


def _tick_activity_ok(df, mult_actividad):
    vol_mean = df["volume"].rolling(100, min_periods=100).mean()
    activity_ok = df["volume"].shift(1) > (mult_actividad * vol_mean.shift(1))
    return activity_ok.fillna(False)


def _common_frame(df_a, df_b):
    idx = df_a.index.intersection(df_b.index)
    a = df_a.loc[idx].sort_index()
    b = df_b.loc[idx].sort_index()
    return a, b, idx


def indicators(df_a, df_b, lookback, atr_len, umbral, umbral_salida, mult_actividad):
    a, b, idx = _common_frame(df_a, df_b)
    sess = _session_id(idx)

    norm_a, first_bar_a = _norm_move(a, lookback, atr_len, sess)
    norm_b, first_bar_b = _norm_move(b, lookback, atr_len, sess)

    d = (norm_a - norm_b).shift(1)

    act_a = _tick_activity_ok(a, mult_actividad)
    act_b = _tick_activity_ok(b, mult_actividad)
    activity_ok = act_a & act_b

    not_first_bar = ~(first_bar_a | first_bar_b)

    last_bar_of_session = sess.ne(sess.shift(-1))
    last_bar_of_session.iloc[-1] = True

    out = pd.DataFrame(
        {
            "norm_a": norm_a,
            "norm_b": norm_b,
            "d": d,
            "activity_ok": activity_ok,
            "not_first_bar": not_first_bar,
            "last_bar_of_session": last_bar_of_session,
            "session": sess,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, lookback, atr_len, umbral, umbral_salida, mult_actividad):
    ind = indicators(df_a, df_b, lookback, atr_len, umbral, umbral_salida, mult_actividad)
    idx = ind.index

    d = ind["d"]
    valid = d.notna() & ind["not_first_bar"] & ind["activity_ok"]

    entradas_largo = valid & (d < -umbral)
    entradas_corto = valid & (d > umbral)

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)

    salidas_largo = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    d_vals = d.values
    sess_vals = ind["session"].values
    last_bar_vals = ind["last_bar_of_session"].values
    n = len(idx)

    hold_max = max(lookback * 4, atr_len * 2, 20)

    in_long = False
    in_short = False
    bars_held = 0
    entry_session = None

    el = entradas_largo.values.copy()
    ec = entradas_corto.values.copy()
    sl = np.zeros(n, dtype=bool)
    sc = np.zeros(n, dtype=bool)

    for i in range(n):
        dv = d_vals[i]
        cur_sess = sess_vals[i]

        if in_long or in_short:
            bars_held += 1
            exit_now = False

            if not np.isnan(dv):
                if in_long and dv >= -umbral_salida:
                    exit_now = True
                if in_short and dv <= umbral_salida:
                    exit_now = True

            if bars_held >= hold_max:
                exit_now = True

            if last_bar_vals[i] or cur_sess != entry_session:
                exit_now = True

            if exit_now:
                if in_long:
                    sl[i] = True
                else:
                    sc[i] = True
                in_long = False
                in_short = False
                bars_held = 0
                entry_session = None
                el[i] = False
                ec[i] = False
                continue
            else:
                el[i] = False
                ec[i] = False
                continue

        if el[i] and ec[i]:
            el[i] = False
            ec[i] = False

        if el[i]:
            in_long = True
            bars_held = 0
            entry_session = cur_sess
        elif ec[i]:
            in_short = True
            bars_held = 0
            entry_session = cur_sess

    entradas_largo = pd.Series(el, index=idx)
    entradas_corto = pd.Series(ec, index=idx)
    salidas_largo = pd.Series(sl, index=idx)
    salidas_corto = pd.Series(sc, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto