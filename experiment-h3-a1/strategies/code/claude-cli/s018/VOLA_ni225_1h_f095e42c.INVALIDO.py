import pandas as pd
import numpy as np

PARAM_SPACE = {
    "p": (3, 20, "int"),          # sesiones (dias) completas para la vol corta
    "q": (0.3, 0.95, "float"),    # umbral de compresion: vol_prev < q * vol_larga
    "h": (1, 8, "int"),           # barras horarias mantenidas tras la entrada
    "mult": (1.2, 3.5, "float"),  # multiplicador de vol_prev para salida por expansion
}


def _session_true_range(high, low, close):
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def _session_key(df):
    # Un dia natural = una sesion (Tokio abre y cierra dentro del mismo dia).
    return pd.Series(df.index.normalize(), index=df.index)


def _daily_frame(df, session_key):
    daily = df.groupby(session_key).agg(
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
    )
    daily = daily.sort_index()
    return daily


def indicators(df, p, q, h, mult):
    session_key = _session_key(df)
    daily = _daily_frame(df, session_key)

    daily_tr = _session_true_range(daily["high"], daily["low"], daily["close"])

    # Todo lo que sigue esta desplazado un dia: solo usa sesiones YA CERRADAS
    # antes de la sesion en curso (nunca la sesion de hoy).
    vol_prev_daily = daily_tr.shift(1).rolling(p, min_periods=p).mean()
    vol_larga_daily = daily_tr.shift(1).rolling(3 * p, min_periods=3 * p).mean()
    last_close_daily = daily["close"].shift(1)
    min_close_p_daily = daily["close"].shift(1).rolling(p, min_periods=p).min()

    vol_prev = session_key.map(vol_prev_daily)
    vol_larga = session_key.map(vol_larga_daily)
    last_session_close = session_key.map(last_close_daily)
    min_close_p = session_key.map(min_close_p_daily)

    # Deteccion de primera barra de cada sesion (apertura de Tokio),
    # solo con datos pasados (comparacion contra la barra anterior).
    key_vals = session_key.values
    new_session = np.empty(len(df), dtype=bool)
    new_session[0] = True
    new_session[1:] = key_vals[1:] != key_vals[:-1]

    bar_true_range = _session_true_range(df["high"], df["low"], df["close"])

    out = pd.DataFrame(index=df.index)
    out["new_session"] = new_session.astype(int)
    out["vol_prev"] = vol_prev
    out["vol_larga"] = vol_larga
    out["vol_ratio"] = vol_prev / vol_larga
    out["last_session_close"] = last_session_close
    out["min_close_p"] = min_close_p
    out["bar_true_range"] = bar_true_range
    out["compresion_ok"] = (vol_prev < q * vol_larga).astype(int)
    out["no_liquidacion_ok"] = (last_session_close > min_close_p).astype(int)
    return out


def generate_signals(df, p, q, h, mult):
    ind = indicators(df, p, q, h, mult)

    new_session = ind["new_session"].to_numpy().astype(bool)
    cond1 = (ind["vol_prev"] < q * ind["vol_larga"]).to_numpy()
    cond2 = (ind["last_session_close"] > ind["min_close_p"]).to_numpy()

    entry_candidate = new_session & cond1 & cond2

    vol_prev_arr = ind["vol_prev"].to_numpy()
    tr_arr = ind["bar_true_range"].to_numpy()

    n = len(df)
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    entry_vol_prev = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            tr_i = tr_arr[i]
            expanded = (
                not np.isnan(tr_i)
                and not np.isnan(entry_vol_prev)
                and tr_i > mult * entry_vol_prev
            )
            time_exit = bars_held >= h
            if expanded or time_exit:
                exits_arr[i] = True
                in_position = False
        elif entry_candidate[i]:
            entries_arr[i] = True
            in_position = True
            entry_idx = i
            entry_vol_prev = vol_prev_arr[i]

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits