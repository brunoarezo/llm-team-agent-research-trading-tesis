import pandas as pd
import numpy as np

PARAM_SPACE = {
    "gap_umbral": (0.001, 0.02, "float"),
    "hold_bars": (1, 8, "int"),
    "gap_lookback": (10, 80, "int"),
}


def _session_id(index):
    return pd.Series(index.date, index=index)


def indicators(df, gap_umbral, hold_bars, gap_lookback):
    sess = _session_id(df.index)
    sess_change = sess.ne(sess.shift(1))

    # Primera barra de cada sesion
    is_first_bar = sess_change.copy()
    is_first_bar.iloc[0] = True

    # Precio de cierre y low de la sesion previa (constante dentro de la sesion)
    prev_session_close = df["close"].where(is_first_bar).shift(1).ffill()
    prev_session_low = df["low"].where(is_first_bar).shift(1).ffill()

    # Pero necesitamos el close/low de la ULTIMA barra de la sesion anterior,
    # no el shift(1) de la primera barra (que seria ella misma shift). Usamos
    # el ultimo valor conocido de close/low justo antes de que cambie la sesion.
    last_close_of_session = df["close"].shift(1)
    last_low_of_session = df["low"].shift(1)
    prev_close_at_open = last_close_of_session.where(is_first_bar).ffill()
    prev_low_at_open = last_low_of_session.where(is_first_bar).ffill()

    open_price = df["open"]
    gap_bps = (open_price - prev_close_at_open) / prev_close_at_open

    # ATR de gap: media de |gap| en las primeras barras de sesion, historico
    gap_abs_first = gap_bps.abs().where(is_first_bar)
    gap_atr = gap_abs_first.rolling(gap_lookback, min_periods=1).mean().ffill()

    midpoint = df["low"] + 0.5 * (df["high"] - df["low"])
    close_above_mid = df["close"] > midpoint

    recovers_prev_range = df["close"] > prev_low_at_open

    gap_down_flag = gap_bps < -gap_umbral

    bars_since_session_start = (
        pd.Series(np.arange(len(df)), index=df.index)
        - pd.Series(np.arange(len(df)), index=df.index).where(is_first_bar).ffill()
    )

    out = pd.DataFrame(
        {
            "gap_bps": gap_bps,
            "gap_atr": gap_atr,
            "midpoint": midpoint,
            "close_above_mid": close_above_mid.astype(float),
            "recovers_prev_range": recovers_prev_range.astype(float),
            "is_first_bar": is_first_bar.astype(float),
            "gap_down_flag": gap_down_flag.astype(float),
            "bars_since_session_start": bars_since_session_start,
        },
        index=df.index,
    )
    return out


def generate_signals(df, gap_umbral, hold_bars, gap_lookback):
    ind = indicators(df, gap_umbral, hold_bars, gap_lookback)

    is_first_bar = ind["is_first_bar"] > 0.5
    gap_down_flag = ind["gap_down_flag"] > 0.5
    close_above_mid = ind["close_above_mid"] > 0.5
    recovers_prev_range = ind["recovers_prev_range"] > 0.5

    entries = is_first_bar & gap_down_flag & close_above_mid & recovers_prev_range
    entries = entries.fillna(False)

    sess = _session_id(df.index)
    sess_change = sess.ne(sess.shift(1))
    is_first_bar_bool = sess_change.copy()
    is_first_bar_bool.iloc[0] = True

    n = len(df)
    pos_idx = np.arange(n)
    session_start_idx = pd.Series(pos_idx, index=df.index).where(is_first_bar_bool).ffill()

    exits = pd.Series(False, index=df.index)
    entry_positions = np.where(entries.values)[0]

    for ep in entry_positions:
        exit_target = ep + hold_bars
        # Encontrar el ultimo indice de la sesion de entrada
        current_session_start = session_start_idx.iloc[ep]
        # Buscar el fin de la sesion: siguiente cambio de sesion - 1
        j = ep
        while j + 1 < n and session_start_idx.iloc[j + 1] == current_session_start:
            j += 1
        session_end = j

        exit_pos = min(exit_target, session_end)
        if exit_pos < n:
            exits.iloc[exit_pos] = True

    exits = exits.fillna(False)

    return entries, exits