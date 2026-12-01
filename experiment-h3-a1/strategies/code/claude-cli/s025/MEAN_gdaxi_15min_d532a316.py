import pandas as pd
import numpy as np

PARAM_SPACE = {
    "or_bars": (1, 4, "int"),
    "overshoot_mult": (0.2, 1.0, "float"),
    "stop_mult": (0.5, 2.0, "float"),
    "max_entry_bars": (4, 16, "int"),
    "max_hold_bars": (8, 24, "int"),
}

_SMA_PERIOD = 200
_SESSION_CLOSE_MINUTES = 17 * 60 + 30  # cierre de Xetra ~17:30 CET
_BAR_LENGTH_MINUTES = 15


def indicators(df, or_bars, overshoot_mult, stop_mult, max_entry_bars, max_hold_bars):
    idx = df.index
    session_date = pd.Series(idx.date, index=idx)

    # número de barra dentro de la sesión (0-indexado), causal: solo cuenta
    # barras ya vistas en el propio grupo/sesión.
    bar_num = df.groupby(session_date).cumcount()

    # hora del día de la propia barra (no depende de filas futuras).
    minutes_of_day = pd.Series(idx.hour * 60 + idx.minute, index=idx)
    is_session_close_bar = (
        minutes_of_day >= (_SESSION_CLOSE_MINUTES - _BAR_LENGTH_MINUTES)
    ).astype(float)

    # rango de apertura: máx/mín acumulado SOLO sobre las barras de apertura
    # (bar_num < or_bars), luego se propaga hacia adelante (ffill) dentro de
    # la sesión -> nunca usa barras futuras respecto a la fila actual.
    is_or_bar = bar_num < or_bars
    or_high_partial = df["high"].where(is_or_bar)
    or_low_partial = df["low"].where(is_or_bar)

    or_high = or_high_partial.groupby(session_date).cummax()
    or_high = or_high.groupby(session_date).ffill()
    or_low = or_low_partial.groupby(session_date).cummin()
    or_low = or_low.groupby(session_date).ffill()

    or_amplitude = or_high - or_low
    or_amplitude_safe = or_amplitude.clip(lower=1e-9)
    or_mid = (or_high + or_low) / 2.0

    bar_mid = (df["high"] + df["low"]) / 2.0
    perforation = (or_low - df["low"]) / or_amplitude_safe

    # media móvil de tendencia, desplazada una barra: solo usa cierres
    # estrictamente anteriores a la barra actual.
    sma200 = df["close"].rolling(window=_SMA_PERIOD, min_periods=_SMA_PERIOD).mean().shift(1)

    session_open_partial = df["open"].where(bar_num == 0)
    session_open = session_open_partial.groupby(session_date).ffill()

    sma_open_partial = sma200.where(bar_num == 0)
    sma_at_open = sma_open_partial.groupby(session_date).ffill()

    trend_diff = session_open - sma_at_open

    overshoot_threshold = or_low - overshoot_mult * or_amplitude
    stop_distance = stop_mult * or_amplitude
    entry_window_end_bar = or_bars + max_entry_bars - 1
    hold_deadline_bar = or_bars + max_hold_bars - 1

    out = pd.DataFrame(index=df.index)
    out["bar_num"] = bar_num.astype(float)
    out["or_high"] = or_high
    out["or_low"] = or_low
    out["or_mid"] = or_mid
    out["or_amplitude"] = or_amplitude
    out["bar_mid"] = bar_mid
    out["perforation"] = perforation
    out["overshoot_threshold"] = overshoot_threshold
    out["stop_distance"] = stop_distance
    out["sma200"] = sma200
    out["session_open"] = session_open
    out["sma_at_open"] = sma_at_open
    out["trend_diff"] = trend_diff
    out["is_session_close_bar"] = is_session_close_bar
    out["entry_window_end_bar"] = float(entry_window_end_bar)
    out["hold_deadline_bar"] = float(hold_deadline_bar)
    return out


def generate_signals(df, or_bars, overshoot_mult, stop_mult, max_entry_bars, max_hold_bars):
    ind = indicators(df, or_bars, overshoot_mult, stop_mult, max_entry_bars, max_hold_bars)

    n = len(df)
    bar_num = ind["bar_num"].values
    or_low = ind["or_low"].values
    or_amplitude = ind["or_amplitude"].values
    or_mid = ind["or_mid"].values
    bar_mid = ind["bar_mid"].values
    trend_diff = ind["trend_diff"].values
    is_session_close_bar = ind["is_session_close_bar"].values.astype(bool)

    session_date = pd.Series(df.index.date, index=df.index).values
    close = df["close"].values
    high = df["high"].values
    low = df["low"].values

    entry_window_end_bar = or_bars + max_entry_bars - 1
    hold_deadline_bar = or_bars + max_hold_bars - 1

    valid_or = ~np.isnan(or_low) & ~np.isnan(or_amplitude) & (or_amplitude > 0)
    within_entry_window = (bar_num >= or_bars) & (bar_num <= entry_window_end_bar)
    perforation_cond = low <= (or_low - overshoot_mult * or_amplitude)
    recovery_cond = close > bar_mid
    trend_cond = ~np.isnan(trend_diff) & (trend_diff > 0)

    candidate = valid_or & within_entry_window & perforation_cond & recovery_cond & trend_cond

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_session = None
    entered_sessions = set()
    stop_price = np.nan
    target_price = np.nan
    session_hold_deadline = np.nan

    for i in range(n):
        cur_session = session_date[i]

        if in_position:
            # todas las condiciones usan solo la barra actual (i) y estado
            # guardado de barras pasadas: nunca datos futuros.
            hit_stop = low[i] <= stop_price
            hit_target = high[i] >= target_price
            hit_time = bar_num[i] >= session_hold_deadline
            hit_session_close = is_session_close_bar[i]
            force_new_session = cur_session != entry_session

            if hit_stop or hit_target or hit_time or hit_session_close or force_new_session:
                exits[i] = True
                in_position = False
        else:
            if candidate[i] and (cur_session not in entered_sessions):
                entries[i] = True
                entered_sessions.add(cur_session)
                in_position = True
                entry_session = cur_session
                entry_price = close[i]
                stop_price = entry_price - stop_mult * or_amplitude[i]
                target_price = or_mid[i]
                session_hold_deadline = hold_deadline_bar

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s