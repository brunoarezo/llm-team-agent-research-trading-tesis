import pandas as pd

PARAM_SPACE = {
    "gap_k": (0.1, 1.5, "float"),
    "atr_n": (5, 30, "int"),
    "trend_n": (100, 1000, "int"),
    "hold_bars": (1, 8, "int"),
    "stop_k": (0.5, 4.0, "float"),
}


def _atr_known_at_session_open(df, atr_n):
    """ATR diario (Wilder simple) calculado únicamente con jornadas ya
    cerradas, asignado a cada día D como el valor conocido ANTES de que
    abra la sesión de D (usa solo datos hasta el cierre de D-1)."""
    daily_close = df["close"].resample("D").last().dropna()
    daily_high = df["high"].resample("D").max().reindex(daily_close.index)
    daily_low = df["low"].resample("D").min().reindex(daily_close.index)

    prev_close = daily_close.shift(1)
    tr = pd.concat(
        [
            daily_high - daily_low,
            (daily_high - prev_close).abs(),
            (daily_low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr_daily = tr.rolling(atr_n, min_periods=atr_n).mean()
    # el valor usable al abrir el día D es el ATR calculado con datos hasta D-1
    return atr_daily.shift(1)


def _session_frame(df, atr_n):
    bar_day = pd.Series(df.index.normalize(), index=df.index)
    is_first_bar = bar_day.ne(bar_day.shift(1))

    atr_for_day = _atr_known_at_session_open(df, atr_n)
    atr_value = bar_day.map(atr_for_day)

    # cierre de la última barra de la sesión previa, propagado durante
    # toda la sesión actual (constante intradía)
    prev_close_at_open = df["close"].shift(1).where(is_first_bar)
    prev_session_close = prev_close_at_open.ffill()

    # mínimo de la barra de entrada (primera barra), propagado durante la sesión
    entry_low_at_open = df["low"].where(is_first_bar)
    entry_low = entry_low_at_open.ffill()

    session_id = is_first_bar.cumsum()
    bar_in_session = df.groupby(session_id).cumcount() + 1

    return is_first_bar, atr_value, prev_session_close, entry_low, bar_in_session


def indicators(df, gap_k, atr_n, trend_n, hold_bars, stop_k):
    is_first_bar, atr_value, prev_session_close, entry_low, bar_in_session = _session_frame(
        df, atr_n
    )

    sma_trend = df["close"].rolling(trend_n, min_periods=trend_n).mean()
    gap_threshold = prev_session_close - gap_k * atr_value
    stop_level = entry_low - stop_k * atr_value

    out = pd.DataFrame(index=df.index)
    out["is_first_bar"] = is_first_bar.astype(float)
    out["bar_in_session"] = bar_in_session.astype(float)
    out["atr_value"] = atr_value
    out["prev_session_close"] = prev_session_close
    out["gap_size"] = prev_session_close - df["open"]
    out["gap_threshold"] = gap_threshold
    out["sma_trend"] = sma_trend
    out["entry_low"] = entry_low
    out["stop_level"] = stop_level
    return out


def generate_signals(df, gap_k, atr_n, trend_n, hold_bars, stop_k):
    ind = indicators(df, gap_k, atr_n, trend_n, hold_bars, stop_k)

    is_first_bar = ind["is_first_bar"] > 0.5
    gap_ok = df["open"] < ind["gap_threshold"]
    trend_ok = df["close"] > ind["sma_trend"]

    entries = (is_first_bar & gap_ok & trend_ok).fillna(False)

    time_exit = ind["bar_in_session"] >= hold_bars
    gap_closed_exit = df["close"] > ind["prev_session_close"]
    stop_exit = df["close"] < ind["stop_level"]

    exits = (time_exit | gap_closed_exit | stop_exit).fillna(False)

    return entries, exits