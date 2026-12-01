import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_debilidad": (0.25, 1.5, "float"),
    "lookback_vol": (10, 80, "int"),
    "percentil_vol": (0.4, 0.8, "float"),
    "hold_bars": (1, 3, "int"),
}


def _session_id(index):
    return pd.Series(index.date, index=index)


def indicators(df, umbral_debilidad, lookback_vol, percentil_vol, hold_bars):
    idx = df.index
    session = _session_id(idx)

    # Posición de la barra dentro de la sesión (0-based)
    bar_in_session = session.groupby(session).cumcount() if hasattr(session, "groupby") else None
    # Implementación robusta sin depender de groupby.cumcount en Series no-grouped
    bar_in_session = pd.Series(np.zeros(len(df)), index=idx)
    counts = {}
    sess_vals = session.values
    out_pos = np.zeros(len(df))
    for i, s in enumerate(sess_vals):
        c = counts.get(s, 0)
        out_pos[i] = c
        counts[s] = c + 1
    bar_in_session = pd.Series(out_pos, index=idx)

    # Es la última barra observada hasta el momento de CADA sesión (acumulado, sin mirar al futuro):
    # usamos el conteo final de barras por sesión solo para sesiones YA CERRADAS (pasadas),
    # nunca para la sesión actual en curso. Para eso detectamos cambio de sesión.
    session_change = session != session.shift(1)
    # Número total de barras de la sesión anterior (conocido solo una vez que esa sesión terminó,
    # es decir, al llegar a la primera barra de la sesión siguiente)
    bars_per_session = session.groupby(session).transform("size")

    # Running high/low de la sesión EXCLUYENDO la barra actual (shift(1) dentro de la sesión)
    high_prev = df["high"].groupby(session).apply(lambda s: s.shift(1).cummax())
    low_prev = df["low"].groupby(session).apply(lambda s: s.shift(1).cummin())
    high_prev.index = idx
    low_prev.index = idx
    rng_prev = (high_prev - low_prev).replace(0, np.nan)
    close_pos_in_range = (df["close"] - low_prev) / rng_prev

    # Retorno acumulado de la sesión hasta la barra ANTERIOR (open de la sesión -> close barra anterior)
    session_open = df["open"].groupby(session).transform("first")
    close_prev = df["close"].shift(1)
    # cuando es la primera barra de la sesión, no hay retorno acumulado previo valido -> NaN
    ret_acum_prev = (close_prev - session_open) / session_open
    is_first_bar = bar_in_session == 0
    ret_acum_prev = ret_acum_prev.mask(is_first_bar)

    # Retorno de sesión completo histórico (una vez cerrada la sesión) para calcular volatilidad
    # de retornos de sesión: usamos el retorno total de cada sesión ANTERIOR ya cerrada.
    session_close_last = df["close"].groupby(session).transform("last")
    session_ret_full = (session_close_last - session_open) / session_open
    # un valor por sesión -> lo llevamos a serie diaria por sesión (constante dentro de la sesión)
    session_ret_series = session_ret_full.groupby(session).transform("first")
    # Para evitar look-ahead: en cualquier barra de la sesión actual, el retorno "completo" de ESA
    # sesión usa el cierre final de la sesión, lo cual es futuro. Por eso la volatilidad se calcula
    # SOLO con sesiones previas ya cerradas: construimos una serie de un valor por sesión y la
    # desplazamos una sesión hacia atras antes de expandir rolling.
    unique_sessions = pd.Series(session_ret_full.values, index=session.values).groupby(level=0).first()
    unique_sessions = unique_sessions.sort_index()
    vol_sessional = unique_sessions.rolling(lookback_vol, min_periods=max(5, lookback_vol // 3)).std()
    vol_sessional_shifted = vol_sessional.shift(1)  # solo sesiones estrictamente anteriores
    vol_map = vol_sessional_shifted.to_dict()
    vol_series = session.map(vol_map)

    ret_acum_prev_std = ret_acum_prev / vol_series.replace(0, np.nan)

    # Volumen de la barra de cierre de cada sesión (se conoce solo tras cerrar esa sesión).
    # Serie por sesión con el volumen de su última barra, desplazada una sesión para no mirar al futuro.
    last_bar_vol = df["volume"].groupby(session).transform("last")
    unique_last_vol = pd.Series(last_bar_vol.values, index=session.values).groupby(level=0).first()
    unique_last_vol = unique_last_vol.sort_index()
    vol_rank = unique_last_vol.rolling(20, min_periods=5).apply(
        lambda s: (s.rank(pct=True).iloc[-1]) if len(s.dropna()) > 1 else np.nan
    )
    vol_rank_shifted = vol_rank.shift(1)
    vol_rank_map = vol_rank_shifted.to_dict()
    close_vol_percentile = session.map(vol_rank_map)

    # Volumen de la barra ACTUAL comparado contra el umbral histórico (percentil de barras de cierre
    # anteriores). Esta comparación es válida solo en la propia barra de cierre; en otras barras no
    # se usa para señal, pero se expone igual como indicador continuo.
    hist_last_vols = unique_last_vol.rolling(20, min_periods=5)
    threshold_vol = hist_last_vols.quantile(percentil_vol).shift(1)
    threshold_vol_map = threshold_vol.to_dict()
    vol_threshold_series = session.map(threshold_vol_map)
    current_vol_vs_threshold = df["volume"] - vol_threshold_series

    # Marca de "última barra de la sesión en curso hasta ahora": comparamos posición actual contra
    # el número de barras que tuvo la sesión ANTERIOR (proxy, sin mirar al futuro de la sesión actual).
    prev_session_bars_map = {}
    sess_list = list(unique_sessions.index)
    for i, s in enumerate(sess_list):
        if i == 0:
            prev_session_bars_map[s] = np.nan
        else:
            prev_s = sess_list[i - 1]
            prev_session_bars_map[s] = bars_per_session[session == prev_s].iloc[0] if (session == prev_s).any() else np.nan
    expected_last_pos = session.map(prev_session_bars_map) - 1
    is_near_session_end = (bar_in_session >= expected_last_pos) & expected_last_pos.notna()

    out = pd.DataFrame(index=idx)
    out["close_pos_in_range"] = close_pos_in_range
    out["ret_acum_prev_std"] = ret_acum_prev_std
    out["close_vol_percentile"] = close_vol_percentile
    out["current_vol_vs_threshold"] = current_vol_vs_threshold
    out["bar_in_session"] = bar_in_session
    out["is_near_session_end"] = is_near_session_end.astype(float)
    out["session_id"] = pd.factorize(session.values)[0]
    return out


def generate_signals(df, umbral_debilidad, lookback_vol, percentil_vol, hold_bars):
    ind = indicators(df, umbral_debilidad, lookback_vol, percentil_vol, hold_bars)
    idx = df.index

    entries_raw = (
        ind["is_near_session_end"].astype(bool)
        & (ind["close_pos_in_range"] <= 0.25)
        & (ind["ret_acum_prev_std"] < -umbral_debilidad)
        & (ind["close_vol_percentile"] >= percentil_vol)
    )
    entries_raw = entries_raw.fillna(False)

    entries = pd.Series(False, index=idx)
    exits = pd.Series(False, index=idx)

    entry_positions = np.where(entries_raw.values)[0]
    n = len(idx)
    for pos in entry_positions:
        entries.iloc[pos] = True
        exit_pos = pos + hold_bars
        if exit_pos < n:
            exits.iloc[exit_pos] = True
        else:
            exits.iloc[n - 1] = True

    return entries, exits