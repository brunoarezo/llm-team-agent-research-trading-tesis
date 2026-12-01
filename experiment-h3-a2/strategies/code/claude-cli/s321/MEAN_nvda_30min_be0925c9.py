import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_sigma": (0.5, 3.0, "float"),
    "min_bars": (2, 8, "int"),
    "hold_max": (2, 13, "int"),
    "bars_per_session": (10, 16, "int"),
}


def _session_bar_index(df, bars_per_session):
    # Posición de cada barra dentro de su sesión, asumiendo sesiones
    # completas y contiguas en el índice (0 = primera barra del día).
    n = len(df)
    idx = np.arange(n) % bars_per_session
    return idx


def indicators(df, k_sigma, min_bars, hold_max, bars_per_session):
    close = df["close"]
    bar_pos = _session_bar_index(df, bars_per_session)
    bar_pos_s = pd.Series(bar_pos, index=df.index)

    # id de sesión sintético a partir de la posición: cada vez que
    # bar_pos vuelve a 0 empieza una sesión nueva.
    session_id = (bar_pos_s == 0).cumsum()

    # Media y desviación acumuladas SOLO con barras ya cerradas de la
    # sesión actual (excluye la barra en curso): se calculan sobre el
    # cierre de la barra anterior dentro de la sesión.
    grouped_close = close.groupby(session_id)
    cum_mean_incl = grouped_close.expanding().mean().reset_index(level=0, drop=True)
    cum_std_incl = grouped_close.expanding().std().reset_index(level=0, drop=True)

    # Desplazar una barra dentro de cada sesión para usar solo barras
    # cerradas previas a la actual (sin mirar el propio cierre actual).
    cum_mean = cum_mean_incl.groupby(session_id).shift(1)
    cum_std = cum_std_incl.groupby(session_id).shift(1)

    # Número de barras cerradas disponibles antes de la actual, dentro
    # de la sesión (posición dentro de la sesión = nº de barras previas).
    n_closed = bar_pos_s.astype(float)

    dev = close - cum_mean
    zscore = dev / cum_std.replace(0, np.nan)

    # Posición dentro de la sesión (para identificar la última barra,
    # usando solo bars_per_session, un parámetro fijo conocido de antemano,
    # no información futura del propio día).
    is_last_bar = (bar_pos_s == (bars_per_session - 1)).astype(int)

    out = pd.DataFrame(index=df.index)
    out["session_id"] = session_id
    out["bar_pos"] = bar_pos_s
    out["n_closed_bars"] = n_closed
    out["cum_mean"] = cum_mean
    out["cum_std"] = cum_std
    out["zscore"] = zscore
    out["is_last_bar"] = is_last_bar
    return out


def generate_signals(df, k_sigma, min_bars, hold_max, bars_per_session):
    ind = indicators(df, k_sigma, min_bars, hold_max, bars_per_session)
    close = df["close"]

    enough_bars = ind["n_closed_bars"] >= min_bars
    not_last_bar = ind["is_last_bar"] == 0
    below_threshold = close < (ind["cum_mean"] - k_sigma * ind["cum_std"])

    entries = (
        enough_bars
        & not_last_bar
        & below_threshold
        & ind["cum_mean"].notna()
        & ind["cum_std"].notna()
    ).fillna(False)

    # Salida por reversión a la media acumulada del día (usando el
    # cierre actual contra la media acumulada YA calculada con barras
    # previas, sin mirar el futuro).
    reverted = close >= ind["cum_mean"]
    reverted = reverted.fillna(False)

    forced_close = (ind["is_last_bar"] == 1)

    # Salida por tiempo máximo en posición: se cuenta desde la entrada
    # usando únicamente información pasada/actual, barra a barra, sin
    # bucles sobre el futuro.
    entry_idx = pd.Series(np.where(entries, np.arange(len(df)), np.nan), index=df.index)
    entry_idx_ffill = entry_idx.ffill()
    bars_since_entry = pd.Series(np.arange(len(df)), index=df.index) - entry_idx_ffill
    time_exit = (bars_since_entry >= hold_max) & entry_idx_ffill.notna()

    exits = (reverted | forced_close | time_exit).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits