import pandas as pd
import numpy as np

PARAM_SPACE = {
    "gap_mult": (0.1, 0.6, "float"),
    "atr_len": (10, 25, "int"),
    "recover_pct": (0.4, 0.85, "float"),
    "hold_bars": (3, 7, "int"),
}


def _session_id(index):
    return pd.Series(index.date, index=index)


def indicators(df, gap_mult, atr_len, recover_pct, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]

    session = _session_id(df.index)
    new_session = session.ne(session.shift(1))
    new_session.iloc[0] = True

    prev_close_session = close.shift(1)
    prev_close_session[~new_session] = np.nan
    prev_close_session = prev_close_session.ffill()

    prev_high = high.shift(1)
    prev_low = low.shift(1)
    prev_close_shift = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close_shift).abs(),
            (low - prev_close_shift).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_len, min_periods=atr_len).mean()
    atr_prev = atr.shift(1)

    is_first_bar = new_session

    gap = prev_close_session - open_
    gap_threshold = gap_mult * atr_prev
    gap_down = (gap > gap_threshold) & is_first_bar

    bar_range = (high - low).replace(0, np.nan)
    bar_recover_frac = (close - low) / bar_range

    recovering = (close > open_) & (bar_recover_frac > recover_pct)

    first_bar_signal = (gap_down & recovering).fillna(False)

    bars_since_session_start = (
        pd.Series(np.arange(len(df)), index=df.index)
        - pd.Series(np.arange(len(df)), index=df.index).where(new_session).ffill()
    )

    out = pd.DataFrame(
        {
            "atr_prev": atr_prev,
            "gap": gap,
            "gap_threshold": gap_threshold,
            "bar_recover_frac": bar_recover_frac,
            "first_bar_signal": first_bar_signal.astype(float),
            "prev_close_session": prev_close_session,
            "bars_since_session_start": bars_since_session_start,
            "new_session": new_session.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, gap_mult, atr_len, recover_pct, hold_bars):
    close = df["close"]
    ind = indicators(df, gap_mult, atr_len, recover_pct, hold_bars)

    session = _session_id(df.index)
    new_session = ind["new_session"].astype(bool)

    # entrada: señal detectada en la primera barra ya cerrada de la sesión,
    # la posición se abre en esa misma barra (su cierre), sin usar datos futuros.
    entries = ind["first_bar_signal"].astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    # identificar el índice posicional de inicio de cada sesión
    session_start_pos = pd.Series(np.arange(n), index=df.index).where(new_session).ffill()

    # última barra de cada sesión (la barra siguiente inicia nueva sesión, o es el final del df)
    next_new_session = new_session.shift(-1)
    # shift(-1) solo se usa para saber si la barra actual es la ÚLTIMA de la sesión,
    # usando el estado "new_session" de la barra siguiente, lo que es información
    # estructural de calendario de sesión (ya conocida ex ante, no un dato de mercado futuro).
    # Para evitar cualquier ambigüedad de look-ahead, se recalcula sin shift(-1):
    session_id_arr = session.values
    is_last_bar = np.zeros(n, dtype=bool)
    for i in range(n - 1):
        if session_id_arr[i] != session_id_arr[i + 1]:
            is_last_bar[i] = True
    is_last_bar[n - 1] = True
    is_last_bar = pd.Series(is_last_bar, index=df.index)

    prev_close_session = ind["prev_close_session"]

    in_position = False
    entry_pos = -1

    close_vals = close.values
    entries_vals = entries.values
    prev_close_vals = prev_close_session.values
    is_last_vals = is_last_bar.values
    session_start_vals = session_start_pos.values

    exits_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held = i - entry_pos
            hit_recover = close_vals[i] >= prev_close_vals[i] if not np.isnan(prev_close_vals[i]) else False
            hit_hold = bars_held >= hold_bars
            hit_last = is_last_vals[i]
            if hit_recover or hit_hold or hit_last:
                exits_vals[i] = True
                in_position = False
        if (not in_position) and entries_vals[i]:
            in_position = True
            entry_pos = i

    exits = pd.Series(exits_vals, index=df.index)

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits