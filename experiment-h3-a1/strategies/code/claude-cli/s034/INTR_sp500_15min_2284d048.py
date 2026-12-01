import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k": (0.3, 2.5, "float"),
    "ventana_sesiones": (10, 60, "int"),
    "b_barras": (1, 6, "int"),
    "max_barras_en_pos": (4, 40, "int"),
}

_SESSION_GAP_MINUTES = 20  # hueco temporal típico del corte de mantenimiento diario
_CASH_OPEN_HOUR = 9
_CASH_OPEN_MINUTE = 30


def _session_structure(df):
    idx = df.index.to_series()
    gap = idx.diff()
    # una nueva sesión empieza en la primera barra del dataset o tras un hueco
    # temporal (el corte de mantenimiento nocturno del Globex)
    is_open = gap.isna() | (gap > pd.Timedelta(minutes=_SESSION_GAP_MINUTES))
    session_id = is_open.cumsum()
    bar_pos = session_id.groupby(session_id).cumcount()
    return session_id, bar_pos


def indicators(df, k, ventana_sesiones, b_barras, max_barras_en_pos):
    session_id, bar_pos = _session_structure(df)

    ret = (df["close"] - df["open"]) / df["open"]
    bar_range = df["high"] - df["low"]

    is_first_bar = bar_pos == 0
    first_ret_per_bar = ret.where(is_first_bar)
    first_range_per_bar = bar_range.where(is_first_bar)

    first_ret_session = first_ret_per_bar.groupby(session_id).first()
    first_range_session = first_range_per_bar.groupby(session_id).first()
    close_session_last = df["close"].groupby(session_id).last()

    min_periods = max(5, ventana_sesiones // 4)

    # stats de la PRIMERA barra de cada sesión, calculadas solo con sesiones
    # estrictamente anteriores (shift(1) a nivel de sesión evita usar la
    # sesión actual, y por tanto cualquier información futura)
    ret_std_session = (
        first_ret_session.rolling(window=ventana_sesiones, min_periods=min_periods)
        .std()
        .shift(1)
    )
    range_median_session = (
        first_range_session.rolling(window=ventana_sesiones, min_periods=min_periods)
        .median()
        .shift(1)
    )
    prev_close_session = close_session_last.shift(1)

    thr_std = session_id.map(ret_std_session)
    thr_range_median = session_id.map(range_median_session)
    prev_session_close = session_id.map(prev_close_session)

    out = pd.DataFrame(index=df.index)
    out["session_id"] = session_id
    out["bar_pos"] = bar_pos
    out["ret"] = ret
    out["bar_range"] = bar_range
    out["thr_std_first_bar"] = thr_std
    out["thr_range_median_first_bar"] = thr_range_median
    out["prev_session_close"] = prev_session_close
    out["entry_gap"] = ret + k * thr_std          # negativo => dispara condición de retorno
    out["range_gap"] = bar_range - thr_range_median  # positivo => dispara condición de rango
    out["recover_gap"] = df["close"] - prev_session_close
    return out


def generate_signals(df, k, ventana_sesiones, b_barras, max_barras_en_pos):
    ind = indicators(df, k, ventana_sesiones, b_barras, max_barras_en_pos)

    eligible_window = ind["bar_pos"] < b_barras
    has_history = ind["thr_std_first_bar"].notna() & ind["thr_range_median_first_bar"].notna()
    cond_ret = ind["entry_gap"] < 0
    cond_range = ind["range_gap"] > 0

    entries = (eligible_window & has_history & cond_ret & cond_range).fillna(False)

    is_cash_open = pd.Series(
        (df.index.hour == _CASH_OPEN_HOUR) & (df.index.minute == _CASH_OPEN_MINUTE),
        index=df.index,
    )
    recovered = (df["close"] >= ind["prev_session_close"]).fillna(False)
    forced_time_exit = ind["bar_pos"] >= (b_barras - 1 + max_barras_en_pos)

    exits = (is_cash_open | recovered | forced_time_exit).fillna(False)

    return entries, exits