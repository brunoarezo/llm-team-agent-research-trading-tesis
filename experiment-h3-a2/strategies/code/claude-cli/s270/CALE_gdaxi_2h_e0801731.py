import pandas as pd

PARAM_SPACE = {
    "dia_entrada": (0, 4, "int"),
    "hora_entrada": (8, 17, "int"),
    "ma_len": (5, 60, "int"),
    "hold_bars": (1, 20, "int"),
    "stop_atr": (0.5, 5.0, "float"),
}


def indicators(df, dia_entrada, hora_entrada, ma_len, hold_bars, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Cierre diario "materializado": el último precio observado cada día natural.
    daily_close = close.resample("1D").last().dropna()
    daily_ma = daily_close.rolling(ma_len, min_periods=ma_len).mean()

    # Se usa el día ANTERIOR ya cerrado (shift(1)), nunca la sesión en curso.
    prior_daily_close = daily_close.shift(1)
    prior_daily_ma = daily_ma.shift(1)

    prior_close_intraday = prior_daily_close.reindex(df.index, method="ffill")
    prior_ma_intraday = prior_daily_ma.reindex(df.index, method="ffill")

    # ATR(14) causal: true range con el cierre previo de la propia serie intradía.
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14, min_periods=14).mean()

    out = pd.DataFrame(index=df.index)
    out["prior_daily_close"] = prior_close_intraday
    out["prior_daily_ma"] = prior_ma_intraday
    out["atr14"] = atr14
    return out


def generate_signals(df, dia_entrada, hora_entrada, ma_len, hold_bars, stop_atr):
    ind = indicators(df, dia_entrada, hora_entrada, ma_len, hold_bars, stop_atr)

    # Filtro de tendencia: el cierre diario previo debe estar por encima de su media.
    trend_ok = (ind["prior_daily_close"] > ind["prior_daily_ma"]).fillna(False)

    # Ventana temporal: un día y una hora fijos de la semana.
    dow = pd.Series(df.index.dayofweek, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)
    timing_ok = (dow == dia_entrada) & (hour == hora_entrada)

    entries = (timing_ok & trend_ok).astype(bool)

    # Salida por tiempo: exactamente hold_bars barras después de cada entrada.
    time_exit = entries.shift(hold_bars).fillna(False).astype(bool)

    # Salida por stop: se propaga el low y el ATR de la barra de entrada mientras
    # no llegue una entrada nueva (ffill causal, nunca mira hacia adelante).
    entry_low = df["low"].where(entries).ffill()
    entry_atr = ind["atr14"].where(entries).ffill()
    stop_level = entry_low - stop_atr * entry_atr
    stop_exit = (df["close"] < stop_level).fillna(False)

    exits = (time_exit | stop_exit).astype(bool)

    return entries, exits