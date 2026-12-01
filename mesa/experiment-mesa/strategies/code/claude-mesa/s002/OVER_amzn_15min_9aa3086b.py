import pandas as pd
import numpy as np

PARAM_SPACE = {
    "pct_vr_max": (0.15, 0.85, "float"),
    "pos_cierre_max": (0.15, 0.65, "float"),
    "vent_pct": (20, 150, "int"),
    "salida_barras": (2, 20, "int"),
}


def _session_structures(df):
    """Construye, de forma estrictamente causal, el id de sesion y el rango
    (rank) de cada barra DENTRO de su sesion, contando solo barras ya vistas
    (incluida la actual). No usa el tamano total de la sesion (eso exigiria
    ver barras futuras de la misma sesion), solo el orden de aparicion."""
    idx = df.index
    date = pd.DatetimeIndex(idx).normalize()
    session_id = pd.Series(pd.factorize(date, sort=False)[0], index=idx)
    rank_from_start = session_id.groupby(session_id).cumcount()
    return session_id, rank_from_start


def indicators(df, pct_vr_max, pos_cierre_max, vent_pct, salida_barras):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    idx = df.index

    session_id, rank_from_start = _session_structures(df)

    # Barra "-2" de una sesion regular de 26 barras = la barra numero 25
    # contada causalmente desde el inicio de la sesion (rank == 24). En una
    # jornada corta (media sesion) este rank nunca se alcanza, por lo que
    # queda excluida automaticamente sin necesidad de conocer el tamano
    # total de la sesion (que requeriria ver barras futuras de ese mismo
    # dia).
    entry_bar_mask = (rank_from_start == 24)
    # Ventana -26..-2 = ranks 0..24 (25 barras, 24 incrementos), todas ya
    # observadas en o antes de la barra de entrada: nada futuro.
    window_mask = rank_from_start <= 24

    sub = pd.DataFrame(
        {
            "session": session_id[window_mask],
            "close": close[window_mask],
            "high": high[window_mask],
            "low": low[window_mask],
        }
    )

    logclose = np.log(sub["close"])
    logret = logclose.groupby(sub["session"]).diff()
    sq = logret ** 2

    vr_by_session = sq.groupby(sub["session"]).sum()
    hi_max_by_session = sub.groupby("session")["high"].max()
    lo_min_by_session = sub.groupby("session")["low"].min()
    close_last_by_session = sub.groupby("session")["close"].last()

    rango = hi_max_by_session - lo_min_by_session
    pos_cierre_by_session = (close_last_by_session - lo_min_by_session) / rango.replace(0, np.nan)

    vr_series = pd.Series(np.nan, index=idx)
    pos_cierre_series = pd.Series(np.nan, index=idx)

    entry_sessions = session_id[entry_bar_mask]
    vr_series.loc[entry_bar_mask] = entry_sessions.map(vr_by_session).values
    pos_cierre_series.loc[entry_bar_mask] = entry_sessions.map(pos_cierre_by_session).values

    # Umbral de vr: percentil calculado SOLO con las ultimas vent_pct
    # sesiones completas PREVIAS (shift(1) excluye la sesion actual), en la
    # misma ventana de posiciones -26..-2. Nunca usa sesiones futuras.
    vr_entry_vals = vr_series[entry_bar_mask]
    threshold_vals = (
        vr_entry_vals.rolling(window=vent_pct, min_periods=vent_pct)
        .quantile(pct_vr_max)
        .shift(1)
    )
    threshold_series = pd.Series(np.nan, index=idx)
    threshold_series.loc[entry_bar_mask] = threshold_vals.values

    out = pd.DataFrame(
        {
            "vr": vr_series,
            "pos_cierre": pos_cierre_series,
            "vr_threshold": threshold_series,
            "rank_from_start": rank_from_start.astype(float),
        },
        index=idx,
    )
    return out


def generate_signals(df, pct_vr_max, pos_cierre_max, vent_pct, salida_barras):
    close = df["close"]
    idx = df.index

    session_id, rank_from_start = _session_structures(df)

    ind = indicators(df, pct_vr_max, pos_cierre_max, vent_pct, salida_barras)
    entry_bar_mask = (rank_from_start == 24)

    condicion = (
        entry_bar_mask
        & (ind["vr"] <= ind["vr_threshold"])
        & (ind["pos_cierre"] <= pos_cierre_max)
    )
    entries = condicion.fillna(False).astype(bool)

    # Salida causal: rank (desde el inicio) objetivo dentro de la SIGUIENTE
    # sesion. Se usa unicamente el orden de aparicion de barras ya vistas en
    # esa sesion siguiente, nunca su tamano total (eso exigiria conocer su
    # ultima barra antes de tiempo). Limitado a 24 para no exceder la
    # ventana de una sesion de 26 barras.
    target_rank = int(min(max(salida_barras - 1, 0), 24))

    target_mask = (rank_from_start == target_rank)
    positions = np.arange(len(idx))
    target_positions_by_session = pd.Series(
        positions[target_mask.values], index=session_id[target_mask.values]
    )
    target_positions_by_session = target_positions_by_session[
        ~target_positions_by_session.index.duplicated(keep="first")
    ]

    exits = pd.Series(False, index=idx)
    entry_positions = np.where(entries.values)[0]
    for p in entry_positions:
        s = session_id.iloc[p]
        next_session = s + 1
        exit_pos = target_positions_by_session.get(next_session, None)
        if exit_pos is not None:
            exits.iloc[int(exit_pos)] = True

    return entries, exits