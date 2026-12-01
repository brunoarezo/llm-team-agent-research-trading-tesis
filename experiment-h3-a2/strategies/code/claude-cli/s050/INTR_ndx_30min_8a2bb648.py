import pandas as pd
import numpy as np

PARAM_SPACE = {
    "m": (0.25, 1.75, "float"),
    "stop_mult": (0.25, 1.75, "float"),
    "entry_window_bars": (2, 8, "int"),
    "vol_percentile": (35.0, 85.0, "float"),
    "lookback_sessions": (10, 50, "int"),
}

_OPEN_TIME = pd.Timestamp("14:30").time()
_CLOSE_TIME = pd.Timestamp("20:00").time()


def _session_frame(df):
    idx = df.index
    session = pd.Series(idx.normalize(), index=idx)
    times = pd.Series(idx.time, index=idx)
    # posición de cada barra dentro de su sesión (0 = barra de apertura 14:30-15:00,
    # asumiendo que los datos empiezan justo en la apertura de la sesión regular)
    bar_idx = df.groupby(session).cumcount()
    is_open_bar = bar_idx == 0
    return session, times, bar_idx, is_open_bar


def indicators(df, m, stop_mult, entry_window_bars, vol_percentile, lookback_sessions):
    entry_window_bars = int(entry_window_bars)
    lookback_sessions = int(lookback_sessions)

    session, times, bar_idx, is_open_bar = _session_frame(df)

    first_bar_low = df["low"].where(is_open_bar).groupby(session).transform("first")
    first_bar_high = df["high"].where(is_open_bar).groupby(session).transform("first")
    first_bar_range = (first_bar_high - first_bar_low).abs()

    # volumen de tics acumulado de la "primera hora" (barra 0 = 14:30, barra 1 = 15:00),
    # se congela en su valor final desde que se cierra la barra 1 en adelante; el cumsum
    # solo mira hacia atrás dentro de la propia sesión, sin usar barras futuras
    window_vol_contrib = df["volume"].where(bar_idx <= 1, 0.0)
    first_hour_vol_cum = window_vol_contrib.groupby(session).cumsum()

    # serie diaria (una fila por sesión) con el total de volumen de la primera hora
    daily_window_vol = window_vol_contrib.groupby(session).sum()
    daily_threshold = (
        daily_window_vol
        .rolling(lookback_sessions, min_periods=lookback_sessions)
        .quantile(vol_percentile / 100.0)
        .shift(1)  # el umbral del día D solo usa sesiones anteriores a D
    )
    vol_threshold = session.map(daily_threshold)

    entry_trigger_level = first_bar_low - m * first_bar_range
    stop_level = first_bar_low - (m + stop_mult) * first_bar_range

    out = pd.DataFrame(index=df.index)
    out["close"] = df["close"]
    out["bar_idx"] = bar_idx
    out["first_bar_low"] = first_bar_low
    out["first_bar_high"] = first_bar_high
    out["first_bar_range"] = first_bar_range
    out["entry_trigger_level"] = entry_trigger_level
    out["stop_level"] = stop_level
    out["first_hour_vol_cum"] = first_hour_vol_cum
    out["vol_threshold"] = vol_threshold
    return out


def generate_signals(df, m, stop_mult, entry_window_bars, vol_percentile, lookback_sessions):
    entry_window_bars = int(entry_window_bars)
    lookback_sessions = int(lookback_sessions)

    ind = indicators(df, m, stop_mult, entry_window_bars, vol_percentile, lookback_sessions)
    _, times, bar_idx, _ = _session_frame(df)

    in_entry_window = (bar_idx >= 1) & (bar_idx <= entry_window_bars)
    price_extended = df["close"] < ind["entry_trigger_level"]
    vol_confirmed = ind["first_hour_vol_cum"] >= ind["vol_threshold"]

    entries = (
        in_entry_window
        & price_extended
        & vol_confirmed
        & ind["first_bar_range"].notna()
        & ind["vol_threshold"].notna()
    ).fillna(False)

    recover_exit = df["close"] >= ind["first_bar_low"]
    time_exit = times == _CLOSE_TIME
    stop_exit = df["close"] < ind["stop_level"]

    exits = (
        (recover_exit | time_exit | stop_exit)
        & (bar_idx >= 1)
        & ind["first_bar_range"].notna()
    ).fillna(False)

    return entries.astype(bool), exits.astype(bool)