import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_gap": (10, 60, "int"),      # nº de sesiones pasadas para estimar sigma_gap
    "g_min": (0.1, 1.2, "float"),  # borde inferior de la banda de hueco moderado (en unidades de sigma_gap)
    "g_max": (1.0, 3.0, "float"),  # borde superior de la banda de hueco moderado
    "hold_max": (2, 8, "int"),     # nº máximo de barras en posición desde la entrada
    "k_tp": (0.5, 4.0, "float"),   # objetivo de beneficio en múltiplos de ATR
}


def _session_first_bar_flags(df):
    """Serie booleana: True en la primera barra de cada sesión (cambio de fecha
    respecto a la barra anterior). Solo usa la barra actual y la anterior."""
    idx = df.index
    try:
        sess_date = pd.Series(idx.date, index=idx)
    except AttributeError:
        sess_date = pd.Series(idx, index=idx)
    is_first = sess_date.ne(sess_date.shift(1))
    is_first.iloc[0] = True
    return is_first


def indicators(df, n_gap, g_min, g_max, hold_max, k_tp):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]

    is_first = _session_first_bar_flags(df)

    # close de la barra inmediatamente anterior: en la primera barra de sesión
    # coincide exactamente con el close de la última barra de la sesión previa.
    prev_close = close.shift(1)
    raw_gap = np.log(open_ / prev_close)

    # serie compacta a nivel de sesión (un valor por sesión, en su primera barra)
    gap_at_first = raw_gap.where(is_first)
    gap_compact = gap_at_first.dropna()
    # sigma_gap de la sesión s usa solo gaps de sesiones s-n_gap .. s-1 (shift(1) previo al rolling)
    sigma_gap_compact = gap_compact.shift(1).rolling(window=n_gap, min_periods=n_gap).std()
    g_compact = gap_compact / sigma_gap_compact

    sigma_gap = sigma_gap_compact.reindex(df.index)
    g_norm = g_compact.reindex(df.index)

    # ATR causal (media móvil simple del true range, ventana fija)
    atr_n = 14
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    # apertura de la sesión, propagada hacia adelante (conocida desde su propia barra)
    session_open_pts = open_.where(is_first)
    session_open = session_open_pts.ffill()

    session_id = is_first.cumsum()
    bars_since_session_start = session_id.groupby(session_id).cumcount().astype(float)

    tp_distance = k_tp * atr

    out = pd.DataFrame(index=df.index)
    out["gap"] = gap_at_first
    out["sigma_gap"] = sigma_gap
    out["g_norm"] = g_norm
    out["atr"] = atr
    out["session_open"] = session_open
    out["prev_session_close"] = prev_close.where(is_first)
    out["bars_since_session_start"] = bars_since_session_start
    out["tp_distance"] = tp_distance
    out["is_first_bar"] = is_first.astype(float)
    out["session_id"] = session_id.astype(float)
    return out


def generate_signals(df, n_gap, g_min, g_max, hold_max, k_tp):
    ind = indicators(df, n_gap, g_min, g_max, hold_max, k_tp)

    close = df["close"].values
    open_ = df["open"].values
    n = len(df)

    is_first = ind["is_first_bar"].values.astype(bool)
    g_norm = ind["g_norm"].values
    prev_sess_close = ind["prev_session_close"].values
    session_open = ind["session_open"].values
    atr = ind["atr"].values
    bars_since_start = ind["bars_since_session_start"].values

    # tope fijo de barras por sesión europea (horario XETRA ~09:00-17:30, 1h),
    # es una constante de calendario, no información futura del precio.
    session_max_bars = 9

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    entry_atr = np.nan

    for i in range(n):
        if in_position:
            exit_now = False

            # salvaguarda: si por algún motivo empieza una nueva sesión sin
            # haber cerrado, se fuerza el cierre inmediato (nunca overnight)
            if is_first[i] and i != entry_idx:
                exit_now = True

            held = i - entry_idx
            if held >= hold_max:
                exit_now = True

            if close[i] < session_open[i]:
                exit_now = True

            if not np.isnan(entry_atr) and close[i] >= entry_price + k_tp * entry_atr:
                exit_now = True

            if bars_since_start[i] >= session_max_bars - 1:
                exit_now = True

            if exit_now:
                exits[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                entry_atr = np.nan
        else:
            if is_first[i] and not np.isnan(g_norm[i]) and not np.isnan(atr[i]):
                cond_band = (g_norm[i] > g_min) and (g_norm[i] < g_max)
                cond_bull = close[i] > open_[i]
                prevc = prev_sess_close[i]
                cond_above_prev = (not np.isnan(prevc)) and (close[i] > prevc)

                if cond_band and cond_bull and cond_above_prev:
                    entries[i] = True
                    in_position = True
                    entry_idx = i
                    entry_price = close[i]
                    entry_atr = atr[i]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits