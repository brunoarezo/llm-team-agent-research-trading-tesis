import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "session_bars": (3, 9, "int"),      # nº de barras de 1h que forman una sesión de Tokio
    "liq_window": (8, 32, "int"),       # nº de sesiones previas para la mediana de tics de cierre
    "liq_mult": (0.4, 1.6, "float"),    # multiplicador de liquidez mínima exigida
    "ret_floor": (0.005, 0.035, "float"),  # piso de retorno de sesión para no comprar tras estrés
    "hold_bars": (1, 7, "int"),         # barras desde la reapertura hasta la salida
}


def _session_masks(df, session_bars):
    """Devuelve (bar_in_day, is_session_open, is_session_close) de forma causal:
    solo usa la posición de cada barra dentro de su día calendario, conocida
    en el momento en que la barra ocurre."""
    idx = df.index
    day = pd.Series(np.asarray(idx.date), index=idx)
    bar_in_day = day.groupby(day).cumcount()
    is_session_open = bar_in_day == 0
    is_session_close = bar_in_day == (session_bars - 1)
    return bar_in_day, is_session_open, is_session_close


def indicators(df, session_bars, liq_window, liq_mult, ret_floor, hold_bars):
    bar_in_day, is_session_open, is_session_close = _session_masks(df, session_bars)

    # Precio de apertura de la sesión vigente, propagado hacia adelante solo
    # con información ya conocida (ffill nunca mira al futuro).
    open_at_open = df["open"].where(is_session_open)
    session_open_price = open_at_open.reindex(df.index).ffill()

    # Retorno acumulado desde la apertura de la sesión hasta la barra actual;
    # en la barra de cierre coincide con el retorno de la sesión completa.
    session_return = df["close"] / session_open_price - 1.0

    # Volumen (tics) en la barra de cierre de cada sesión.
    close_volume = df["volume"].where(is_session_close)

    # Mediana de los tics de cierre de las liq_window sesiones ANTERIORES
    # (shift(1) excluye la sesión actual, evitando cualquier fuga de información).
    close_series = df.loc[is_session_close, "volume"]
    min_p = max(3, liq_window // 2)
    median_prev = close_series.rolling(window=liq_window, min_periods=min_p).median().shift(1)
    median_close_volume = median_prev.reindex(df.index).ffill()

    liquidity_ratio = close_volume / median_close_volume

    out = pd.DataFrame(
        {
            "bar_in_day": bar_in_day.astype(float),
            "session_open_price": session_open_price,
            "session_return": session_return,
            "close_volume": close_volume,
            "median_close_volume": median_close_volume,
            "liquidity_ratio": liquidity_ratio,
        },
        index=df.index,
    )
    return out


def generate_signals(df, session_bars, liq_window, liq_mult, ret_floor, hold_bars):
    bar_in_day, is_session_open, is_session_close = _session_masks(df, session_bars)
    ind = indicators(df, session_bars, liq_window, liq_mult, ret_floor, hold_bars)

    median_close_volume = ind["median_close_volume"]
    close_volume = ind["close_volume"]
    session_return = ind["session_return"]

    liquidity_ok = close_volume >= (liq_mult * median_close_volume)
    stress_ok = session_return >= (-ret_floor)

    raw_entry = (
        is_session_close
        & median_close_volume.notna()
        & close_volume.notna()
        & liquidity_ok
        & stress_ok
    )
    entries = raw_entry.fillna(False).astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_positions = np.flatnonzero(entries.to_numpy())
    if entry_positions.size > 0:
        open_positions = np.flatnonzero(is_session_open.to_numpy())
        max_hold_pos = entry_positions + 24  # límite duro de 24 barras

        if open_positions.size > 0:
            j = np.searchsorted(open_positions, entry_positions, side="right")
            has_next_open = j < open_positions.size
            j_clip = np.clip(j, 0, open_positions.size - 1)
            next_open_pos = np.where(has_next_open, open_positions[j_clip], entry_positions + 24)
            exit_candidate = next_open_pos + (hold_bars - 1)
            exit_candidate = np.where(has_next_open, exit_candidate, entry_positions + 24)
        else:
            exit_candidate = entry_positions + 24

        final_exit = np.minimum(exit_candidate, max_hold_pos)
        final_exit = np.clip(final_exit, 0, n - 1)
        final_exit = np.unique(final_exit)

        exits.iloc[final_exit] = True

    return entries, exits