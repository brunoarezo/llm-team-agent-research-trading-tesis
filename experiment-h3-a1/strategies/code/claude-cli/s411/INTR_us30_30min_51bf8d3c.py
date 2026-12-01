import pandas as pd
import numpy as np

PARAM_SPACE = {
    "perf_min": (0.0, 0.003, "float"),
    "recup_frac": (0.3, 0.9, "float"),
    "vol_mult": (0.8, 2.5, "float"),
    "hold_bars": (1, 8, "int"),
}


def _session_id(index):
    return pd.Series(index.date, index=index)


def indicators(df, perf_min, recup_frac, vol_mult, hold_bars):
    sess = _session_id(df.index)

    # Posición de la barra dentro de la sesión (0-based)
    bar_pos = sess.groupby(sess).cumcount()

    low = df["low"]
    high = df["high"]
    close = df["close"]
    volume = df["volume"]

    # Mínimo acumulado de las barras YA CERRADAS del día, anteriores a la barra actual
    # (shift(1) para no incluir la barra actual, groupby por sesión para no mezclar días)
    min_prev = low.groupby(sess).apply(lambda s: s.shift(1).cummin())
    min_prev.index = df.index

    # Volumen medio de las barras ya cerradas del día anteriores a la actual
    vol_mean_prev = volume.groupby(sess).apply(lambda s: s.shift(1).expanding().mean())
    vol_mean_prev.index = df.index

    # Condiciones continuas
    perforacion_pct = (min_prev - low) / min_prev  # >0 si low_i perforó min_prev
    recup_frac_bar = (close - low) / (high - low).replace(0, np.nan)
    vol_ratio = volume / vol_mean_prev

    out = pd.DataFrame(index=df.index)
    out["bar_pos"] = bar_pos.values
    out["min_prev"] = min_prev
    out["vol_mean_prev"] = vol_mean_prev
    out["perforacion_pct"] = perforacion_pct
    out["recup_frac_bar"] = recup_frac_bar
    out["vol_ratio"] = vol_ratio
    out["close_above_min_prev"] = (close > min_prev).astype(float)
    return out


def generate_signals(df, perf_min, recup_frac, vol_mult, hold_bars):
    sess = _session_id(df.index)
    ind = indicators(df, perf_min, recup_frac, vol_mult, hold_bars)

    n = len(df)
    bar_pos = ind["bar_pos"].values
    # última barra de cada sesión
    sess_vals = sess.values
    is_last_of_session = np.zeros(n, dtype=bool)
    for i in range(n - 1):
        if sess_vals[i] != sess_vals[i + 1]:
            is_last_of_session[i] = True
    is_last_of_session[-1] = True

    low = df["low"].values
    close = df["close"].values
    high = df["high"].values

    min_prev = ind["min_prev"].values
    vol_mean_prev = ind["vol_mean_prev"].values
    vol_ratio = ind["vol_ratio"].values
    recup_frac_bar = ind["recup_frac_bar"].values

    # Condición de entrada por barra (no primera ni última de la sesión)
    cond_a = low < min_prev * (1 - perf_min)
    cond_b = close > min_prev
    cond_c = recup_frac_bar > recup_frac
    cond_d = vol_ratio > vol_mult

    valid_bar = (bar_pos > 0) & (~is_last_of_session) & np.isfinite(min_prev) & np.isfinite(vol_mean_prev)
    raw_entry_cond = valid_bar & cond_a & cond_b & cond_c & cond_d

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    entry_active = False
    entry_idx = -1
    entry_low = np.nan
    bars_since_entry = 0
    current_sess = None

    for i in range(n):
        if sess_vals[i] != current_sess:
            # nuevo día: resetear estado de "ya hubo entrada esta sesión"
            current_sess = sess_vals[i]
            session_has_entry = False

        if entry_active:
            bars_since_entry += 1
            stop_hit = close[i] < entry_low
            time_exit = bars_since_entry >= hold_bars
            session_end = is_last_of_session[i]
            if stop_hit or time_exit or session_end:
                exits[i] = True
                entry_active = False
                entry_idx = -1
                entry_low = np.nan
                bars_since_entry = 0
            continue

        if (not session_has_entry) and raw_entry_cond[i]:
            entries[i] = True
            session_has_entry = True
            entry_active = True
            entry_idx = i
            entry_low = low[i]
            bars_since_entry = 0
            # si hold_bars <= 0 no aplica (hold_bars siempre >=1 por rango), nada más

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s