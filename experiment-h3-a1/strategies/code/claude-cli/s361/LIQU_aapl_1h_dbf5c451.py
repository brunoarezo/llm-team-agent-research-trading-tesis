import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_gap_std": (10, 60, "int"),
    "g_mult": (0.5, 3.0, "float"),
    "n_trend": (10, 60, "int"),
    "hold_max": (2, 6, "int"),
}


def _session_date(index):
    return pd.Series(index.date, index=index)


def _session_first_bar_mask(session_id):
    return session_id != session_id.shift(1)


def indicators(df, n_gap_std, g_mult, n_trend, hold_max):
    close = df["close"]
    open_ = df["open"]

    session_id = _session_date(df.index)
    is_first_bar = _session_first_bar_mask(session_id)

    # Cierre de la última barra de la sesión previa (prev close), disponible
    # en toda la sesión actual (propagado con ffill solo de valores pasados).
    prev_session_close = close.shift(1).where(is_first_bar).ffill()

    # Gap de apertura de la barra inicial de cada sesión: open actual vs
    # close de sesión previa. Fuera de la primera barra queda NaN.
    gap = (open_ - prev_session_close).where(is_first_bar)

    # Desviación típica de los gaps de apertura de las N sesiones anteriores
    # (solo usa gaps ya materializados, shift(1) para no incluir el actual).
    gap_series_only = gap.dropna()
    gap_std_on_gaps = gap_series_only.rolling(n_gap_std, min_periods=max(5, n_gap_std // 3)).std()
    gap_std_on_gaps = gap_std_on_gaps.shift(1)
    gap_std = gap_std_on_gaps.reindex(df.index).ffill()

    # Media móvil aproximada de N barras diarias con barras de 1h: se usa el
    # cierre de la última barra de cada sesión previa, y se promedia sobre
    # las N sesiones anteriores ya cerradas (sin mirar la sesión en curso).
    session_close_series = close.where(is_first_bar.shift(-1).fillna(False).infer_objects(copy=False))
    # lo anterior es frágil; construimos de forma más directa:
    last_close_per_session = close.groupby(session_id).transform("last")
    # Serie de un valor por sesión (duplicado en todas sus barras), tomamos
    # el primero de cada sesión para construir la serie de cierres diarios.
    daily_close = last_close_per_session[is_first_bar]
    daily_ma = daily_close.rolling(n_trend, min_periods=max(5, n_trend // 3)).mean()
    daily_ma_shifted = daily_ma.shift(1)  # media de sesiones previas a la actual
    trend_ma = daily_ma_shifted.reindex(df.index).ffill()

    bar_in_session = df.groupby(session_id).cumcount()

    out = pd.DataFrame(index=df.index)
    out["gap"] = gap.ffill()
    out["gap_std"] = gap_std
    out["gap_threshold"] = -g_mult * gap_std
    out["prev_session_close"] = prev_session_close
    out["trend_ma"] = trend_ma
    out["is_first_bar"] = is_first_bar
    out["bar_in_session"] = bar_in_session
    out["session_id_code"] = pd.factorize(session_id)[0]
    return out


def generate_signals(df, n_gap_std, g_mult, n_trend, hold_max):
    close = df["close"]
    open_ = df["open"]

    ind = indicators(df, n_gap_std, g_mult, n_trend, hold_max)
    is_first_bar = ind["is_first_bar"]
    bar_in_session = ind["bar_in_session"]
    session_code = ind["session_id_code"]

    gap_bar = (open_ - ind["prev_session_close"])
    gap_sig_bar = gap_bar < (-g_mult * ind["gap_std"])

    first_bar_reverts = close > open_

    not_downtrend = ind["prev_session_close"] > ind["trend_ma"]

    valid_filters = (
        ind["gap_std"].notna()
        & ind["trend_ma"].notna()
        & ind["prev_session_close"].notna()
    )

    entry_cond = (
        is_first_bar
        & gap_sig_bar
        & first_bar_reverts
        & not_downtrend
        & valid_filters
    )

    entries = entry_cond.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    session_codes = session_code.values
    bar_idx = bar_in_session.values
    prev_close_vals = ind["prev_session_close"].values
    close_vals = close.values
    entries_vals = entries.values

    # Precalcular última barra de cada sesión (fin de sesión) para salida
    # obligatoria.
    session_last_bar_idx = {}
    for i in range(n):
        session_last_bar_idx[session_codes[i]] = i  # se sobreescribe hasta quedar el último

    active = False
    entry_bar_count = 0
    entry_session = None
    target_close = np.nan

    for i in range(n):
        if active:
            same_session = session_codes[i] == entry_session
            is_last_bar_of_session = (
                i == n - 1 or session_codes[i + 1] != entry_session
            )
            gap_closed = close_vals[i] >= target_close if not math.isnan(target_close) else False
            hold_exceeded = entry_bar_count >= hold_max

            if (not same_session) or gap_closed or hold_exceeded or is_last_bar_of_session:
                exits.iat[i] = True
                active = False
                entry_bar_count = 0
                entry_session = None
                target_close = np.nan
            else:
                entry_bar_count += 1

        if (not active) and entries_vals[i]:
            active = True
            entry_bar_count = 1
            entry_session = session_codes[i]
            target_close = prev_close_vals[i]

    return entries, exits