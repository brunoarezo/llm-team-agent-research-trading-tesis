import pandas as pd
import numpy as np

PARAM_SPACE = {
    "or_bars": (2, 8, "int"),
    "gap_max": (0.005, 0.04, "float"),
    "hold_max": (4, 16, "int"),
    "stop_atr": (1.0, 4.0, "float"),
    "atr_period": (7, 21, "int"),
}


def _session_id(index):
    return pd.Series(index.date, index=index)


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, or_bars, gap_max, hold_max, stop_atr, atr_period):
    session = _session_id(df.index)
    bar_in_session = session.groupby(session).cumcount()

    # Precio de cierre de la sesión anterior (constante dentro de cada sesión,
    # calculado solo con barras ya cerradas de sesiones previas).
    session_last_close = df["close"].groupby(session).transform("last")
    prev_session_close = session_last_close.groupby(session).transform(
        lambda s: s.iloc[0]
    ).groupby(session).shift(1)
    # El shift anterior opera sobre la serie agrupada; reconstruimos de forma
    # explícita y causal usando solo el primer valor de cada sesión previa.
    unique_sessions = session.drop_duplicates()
    last_close_by_session = df.groupby(session)["close"].last()
    prev_close_map = last_close_by_session.shift(1)
    prev_session_close = session.map(prev_close_map)

    session_open = df.groupby(session)["open"].transform("first")
    gap_return = session_open / prev_session_close - 1.0

    # Rango de apertura: máximo y mínimo de las primeras or_bars barras
    # CERRADAS de la sesión. Se calcula de forma expansiva y solo se
    # considera "definido" (congelado) a partir de que bar_in_session >= or_bars.
    high_roll = df.groupby(session)["high"].transform(
        lambda s: s.rolling(or_bars, min_periods=or_bars).max()
    )
    low_roll = df.groupby(session)["low"].transform(
        lambda s: s.rolling(or_bars, min_periods=or_bars).min()
    )
    # El valor del rango se fija en la barra or_bars-1 (última barra del rango)
    # y se propaga hacia adelante dentro de la misma sesión (ffill causal).
    or_low_frozen = high_roll.copy() * np.nan
    or_low_frozen = low_roll.where(bar_in_session == (or_bars - 1))
    or_low = or_low_frozen.groupby(session).ffill()

    or_high_frozen = high_roll.where(bar_in_session == (or_bars - 1))
    or_high = or_high_frozen.groupby(session).ffill()

    atr = _true_range(df).rolling(atr_period, min_periods=atr_period).mean()

    out = pd.DataFrame(index=df.index)
    out["bar_in_session"] = bar_in_session
    out["session_open"] = session_open
    out["prev_session_close"] = prev_session_close
    out["gap_return"] = gap_return
    out["or_low"] = or_low
    out["or_high"] = or_high
    out["atr"] = atr
    out["or_defined"] = bar_in_session >= or_bars
    return out


def generate_signals(df, or_bars, gap_max, hold_max, stop_atr, atr_period):
    ind = indicators(df, or_bars, gap_max, hold_max, stop_atr, atr_period)

    close = df["close"]
    session = _session_id(df.index)
    or_low = ind["or_low"]
    or_defined = ind["or_defined"]
    gap_ok = ind["gap_return"] >= -gap_max

    below_range = (close < or_low) & or_defined
    below_range_prev = below_range.shift(1).fillna(False)

    # Entrada: la barra anterior cerró por debajo del mínimo del rango
    # (barrido) y la barra actual cierra de nuevo por encima de ese mínimo,
    # con hueco de apertura no excesivamente bajista.
    reclaim = (close > or_low) & or_defined
    entries = below_range_prev & reclaim & gap_ok

    # No reentrar dentro de la misma sesión si ya hay una entrada activa;
    # esto se resuelve más abajo al construir salidas basadas en el tiempo
    # transcurrido desde la entrada.
    atr = ind["atr"]

    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    session_arr = session.to_numpy()
    close_arr = close.to_numpy()
    atr_arr = atr.to_numpy()

    in_position = False
    pos_end = -1
    entry_price = np.nan
    entry_session = None

    exits_arr = np.zeros(n, dtype=bool)
    entries_arr = entries.to_numpy().copy()

    i = 0
    while i < n:
        if not in_position:
            if entries_arr[i]:
                in_position = True
                entry_price = close_arr[i]
                entry_session = session_arr[i]
                bars_held = 0
                i += 1
                continue
            i += 1
            continue
        else:
            # Ya en posición: ignorar nuevas entradas hasta salir.
            entries_arr[i] = False
            bars_held += 1
            session_end = (i == n - 1) or (session_arr[i + 1] != entry_session)
            stop_level = entry_price - stop_atr * atr_arr[i] if not np.isnan(atr_arr[i]) else -np.inf
            hit_stop = close_arr[i] < stop_level
            hit_time = bars_held >= hold_max
            if session_end or hit_stop or hit_time:
                exits_arr[i] = True
                in_position = False
                entry_price = np.nan
                entry_session = None
            i += 1

    entries_final = pd.Series(entries_arr, index=df.index)
    exits_final = pd.Series(exits_arr, index=df.index)

    return entries_final, exits_final