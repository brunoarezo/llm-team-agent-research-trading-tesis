import pandas as pd
import numpy as np

PARAM_SPACE = {
    "or_bars": (2, 4, "int"),
    "vol_mult": (1.1, 3.0, "float"),
    "vol_n": (10, 40, "int"),
    "hold_max": (10, 40, "int"),
    "session_bars": (20, 32, "int"),
}


def _session_id(df):
    dates = df.index.normalize()
    return dates


def _bar_idx_in_session(df):
    session = _session_id(df)
    grp = pd.Series(session, index=df.index)
    idx_in_session = grp.groupby(grp).cumcount()
    return idx_in_session


def indicators(df, or_bars, vol_mult, vol_n, hold_max, session_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    session = _session_id(df)
    bar_idx = _bar_idx_in_session(df)

    # Rango de apertura: max/min de las primeras `or_bars` barras YA CERRADAS
    # de cada sesion, propagado hacia adelante dentro de la misma sesion.
    # Se calcula usando solo barras con bar_idx < or_bars, tomando el valor
    # acumulado hasta ese punto y despues forward-fill dentro de la sesion.
    is_or_bar = bar_idx < or_bars

    high_or = high.where(is_or_bar)
    low_or = low.where(is_or_bar)

    grp = pd.Series(session, index=df.index)
    or_high_running = high_or.groupby(grp).cummax()
    or_low_running = low_or.groupby(grp).cummin()

    # forward-fill dentro de cada sesion: una vez completadas las or_bars
    # barras, el rango queda fijo para el resto de la sesion.
    or_high = or_high_running.groupby(grp).ffill()
    or_low = or_low_running.groupby(grp).ffill()

    # El rango de apertura solo es "valido" (utilizable para entrar) a partir
    # de la barra siguiente a la ultima barra de formacion (bar_idx >= or_bars).
    # Antes de eso no hay rango cerrado disponible.
    or_high = or_high.where(bar_idx >= or_bars)
    or_low = or_low.where(bar_idx >= or_bars)

    # Media de volumen de tics de las ultimas vol_n barras, usando solo datos
    # pasados y la barra actual (rolling estandar, sin center).
    vol_avg = volume.rolling(window=vol_n, min_periods=vol_n).mean()

    # Breakout: cierre actual supera el maximo del rango de apertura (fijado
    # con barras ya cerradas anteriores a la actual) y volumen expandido.
    breakout_level = close - or_high
    vol_ratio = volume / vol_avg

    # Barras restantes de sesion (para modelar el cierre de sesion, sin mirar
    # al futuro: se calcula a partir de session_bars, un parametro fijo, no de
    # informacion real del cierre futuro de la sesion).
    bars_to_session_end = session_bars - 1 - bar_idx

    out = pd.DataFrame({
        "or_high": or_high,
        "or_low": or_low,
        "vol_avg": vol_avg,
        "vol_ratio": vol_ratio,
        "breakout_level": breakout_level,
        "bar_idx": bar_idx.astype(float),
        "bars_to_session_end": bars_to_session_end.astype(float),
    }, index=df.index)

    return out


def generate_signals(df, or_bars, vol_mult, vol_n, hold_max, session_bars):
    ind = indicators(df, or_bars, vol_mult, vol_n, hold_max, session_bars)

    close = df["close"]
    session = _session_id(df)
    bar_idx = ind["bar_idx"]

    or_high = ind["or_high"]
    or_low = ind["or_low"]
    vol_ratio = ind["vol_ratio"]
    bars_to_session_end = ind["bars_to_session_end"]

    has_range = or_high.notna() & or_low.notna() & vol_ratio.notna()

    raw_breakout = has_range & (close > or_high) & (vol_ratio > vol_mult)

    # Solo una entrada por sesion: se toma la primera barra de ruptura valida
    # de cada sesion (usando cummax sobre la propia condicion, sin mirar
    # futuro: es un "ya disparo antes en esta sesion" acumulado hasta la
    # barra actual inclusive).
    grp = pd.Series(session, index=df.index)
    already_fired = raw_breakout.groupby(grp).cumsum().shift(1).fillna(0) > 0
    already_fired = already_fired.groupby(grp).ffill().fillna(False)

    entries = raw_breakout & (~already_fired)
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_pos = False
    entry_bar_pos = -1
    entry_session = None
    entry_or_low = np.nan

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    or_low_arr = or_low.to_numpy()
    bars_to_end_arr = bars_to_session_end.to_numpy()
    session_arr = session.to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_pos:
            held = i - entry_bar_pos
            session_changed = session_arr[i] != entry_session
            hit_stop = close_arr[i] < entry_or_low
            hit_time = held >= hold_max
            hit_session_end = bars_to_end_arr[entry_bar_pos] >= 0 and (
                (bars_to_end_arr[i] <= 0) if not np.isnan(bars_to_end_arr[i]) else session_changed
            )
            hit_session_end = hit_session_end or session_changed

            if hit_stop or hit_time or hit_session_end:
                exits_arr[i] = True
                in_pos = False
                entry_bar_pos = -1
                entry_session = None
                entry_or_low = np.nan
                continue

        if (not in_pos) and entries_arr[i]:
            in_pos = True
            entry_bar_pos = i
            entry_session = session_arr[i]
            entry_or_low = or_low_arr[i]

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits