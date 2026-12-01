import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (20, 120, "int"),      # nº de sesiones diarias pasadas para el percentil de rango
    "pct_rango": (0.2, 0.8, "float"),  # percentil de rango diurno considerado "contenido"
    "ret_min": (-0.03, 0.01, "float"), # retorno diurno mínimo exigido (evita comprar tras derrumbe)
    "bar_close": (3, 15, "int"),       # nº de barra (desde la apertura, 1-indexado) que se trata como cierre de sesión
    "hold_bars": (1, 8, "int"),        # máximo de barras a mantener si no llega la sesión siguiente
}


def _session_features(df):
    """Calcula, de forma estrictamente causal, las series intradía y el
    umbral histórico de rango basado únicamente en sesiones ya cerradas."""

    # Clave de sesión (día calendario). Solo usa el propio timestamp de cada
    # barra, ninguna información de precio futuro.
    date_key = df.index.floor("D")

    grp = df.groupby(date_key)

    bar_idx_in_session = grp.cumcount()                       # 0-indexado, causal
    day_open = grp["open"].transform("first")                 # ya ocurrió, causal
    running_high = grp["high"].cummax()                       # solo pasado+actual
    running_low = grp["low"].cummin()                         # solo pasado+actual

    day_range_so_far = running_high - running_low
    safe_range = day_range_so_far.replace(0.0, np.nan)
    close_pos_in_range = (df["close"] - running_low) / safe_range
    session_ret_so_far = df["close"] / day_open - 1.0

    return date_key, bar_idx_in_session, day_range_so_far, close_pos_in_range, session_ret_so_far


def _range_threshold(df, date_key, lookback, pct_rango):
    """Percentil histórico del rango DIARIO final, calculado únicamente con
    sesiones estrictamente anteriores al día de cada barra (shift(1) diario
    + rolling hacia atrás). Nunca usa el rango del propio día en curso."""

    daily_high = df["high"].resample("D").max()
    daily_low = df["low"].resample("D").min()
    daily_range = (daily_high - daily_low).dropna()

    min_p = max(5, lookback // 3)
    thr_daily = (
        daily_range.shift(1)  # excluye el día actual: solo días ya cerrados
        .rolling(lookback, min_periods=min_p)
        .quantile(pct_rango)
    )

    thr_map = thr_daily.reindex(date_key)
    return pd.Series(thr_map.values, index=df.index)


def indicators(df, lookback, pct_rango, ret_min, bar_close, hold_bars):
    date_key, bar_idx_in_session, day_range_so_far, close_pos_in_range, session_ret_so_far = (
        _session_features(df)
    )
    range_threshold = _range_threshold(df, date_key, lookback, pct_rango)

    is_close_bar = (bar_idx_in_session == (bar_close - 1)).astype(float)

    out = pd.DataFrame(index=df.index)
    out["bar_idx_in_session"] = bar_idx_in_session.astype(float)
    out["day_range_so_far"] = day_range_so_far
    out["range_threshold"] = range_threshold
    out["close_pos_in_range"] = close_pos_in_range
    out["session_ret_so_far"] = session_ret_so_far
    out["is_close_bar"] = is_close_bar
    out["ret_min_level"] = ret_min          # expone el parámetro como serie constante
    out["hold_bars_level"] = float(hold_bars)
    return out


def generate_signals(df, lookback, pct_rango, ret_min, bar_close, hold_bars):
    date_key, bar_idx_in_session, day_range_so_far, close_pos_in_range, session_ret_so_far = (
        _session_features(df)
    )
    range_threshold = _range_threshold(df, date_key, lookback, pct_rango)

    is_close_bar = bar_idx_in_session == (bar_close - 1)

    cond_range = day_range_so_far < range_threshold
    cond_pos = (close_pos_in_range >= 0.15) & (close_pos_in_range <= 0.85)
    cond_ret = session_ret_so_far >= ret_min

    entries = (is_close_bar & cond_range & cond_pos & cond_ret).fillna(False)
    entries = entries.astype(bool)

    # Salida 1: primera barra de la sesión siguiente (bar_idx_in_session == 0)
    first_bar_of_session = (bar_idx_in_session == 0)

    # Salida 2 (fallback causal): si no llega la sesión siguiente en hold_bars
    # barras desde la entrada, se fuerza el cierre. "bars_since_entry" solo
    # usa información pasada (forward-fill del índice de la última entrada).
    n = len(df)
    idx_arr = np.arange(n)
    entry_idx_arr = np.where(entries.values, idx_arr.astype(float), np.nan)
    last_entry_idx = pd.Series(entry_idx_arr, index=df.index).ffill()
    bars_since_entry = idx_arr - last_entry_idx.values
    hold_exit = (~np.isnan(last_entry_idx.values)) & (bars_since_entry >= hold_bars)

    exits = (first_bar_of_session.values | hold_exit)
    exits = pd.Series(exits, index=df.index).fillna(False).astype(bool)

    return entries, exits