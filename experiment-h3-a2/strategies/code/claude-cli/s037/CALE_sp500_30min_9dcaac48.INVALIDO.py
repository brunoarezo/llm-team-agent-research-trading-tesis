import pandas as pd

PARAM_SPACE = {
    "sma_period": (100, 300, "int"),   # SMA de régimen sobre cierres de sesión (días)
    "rv_win": (5, 30, "int"),          # ventana de volatilidad realizada (días)
    "rv_pct": (0.70, 0.99, "float"),   # percentil de corte de la volatilidad realizada
}


def _session_markers(df):
    """Devuelve (is_first_bar, is_last_bar, session_date) por barra, sin usar
    información futura: solo agrupa por fecha calendario y localiza el primer
    y el último timestamp observado dentro de cada sesión."""
    session_date = df.index.normalize()
    ts_series = pd.Series(df.index.values, index=df.index)
    grouped = ts_series.groupby(session_date)
    first_ts = grouped.transform("min").values
    last_ts = grouped.transform("max").values

    is_first = pd.Series(df.index.values == first_ts, index=df.index)
    is_last = pd.Series(df.index.values == last_ts, index=df.index)
    return is_first, is_last, session_date


def indicators(df, sma_period, rv_win, rv_pct):
    is_first, is_last, session_date = _session_markers(df)

    # Serie diaria de cierres de sesión (uno por día, tomado en la última
    # barra de 30min de cada sesión de contado, típicamente 16:00 ET).
    session_close = df.loc[is_last.values, "close"]
    session_close.index = session_date[is_last.values]
    session_close = session_close[~session_close.index.duplicated(keep="last")]

    # Media móvil de régimen (200 sesiones por defecto) sobre cierres diarios,
    # estrictamente retrospectiva (rolling estándar, sin center).
    sma_daily = session_close.rolling(sma_period, min_periods=sma_period).mean()

    # Volatilidad realizada: desviación típica de retornos cierre-a-cierre
    # sobre rv_win sesiones, también retrospectiva.
    daily_ret = session_close.pct_change()
    rv_daily = daily_ret.rolling(rv_win, min_periods=rv_win).std()

    # Umbral de volatilidad: percentil rv_pct de los últimos 250 valores de rv,
    # calculado con ventana móvil (nunca sobre la serie completa).
    rv_threshold_daily = rv_daily.rolling(250, min_periods=60).quantile(rv_pct)

    # Se traslada cada valor diario a todas las barras de esa misma sesión.
    # No hay fuga temporal: el valor de "hoy" solo se usa en la barra de
    # cierre de "hoy" (16:00), momento en el que ya es información conocida.
    sma_on_bars = session_date.map(sma_daily)
    rv_on_bars = session_date.map(rv_daily)
    rv_threshold_on_bars = session_date.map(rv_threshold_daily)

    out = pd.DataFrame(index=df.index)
    out["close"] = df["close"]
    out["sma_regimen"] = sma_on_bars.astype(float)
    out["rv_realizada"] = rv_on_bars.astype(float)
    out["rv_umbral"] = rv_threshold_on_bars.astype(float)
    out["is_session_last_bar"] = is_last
    out["is_session_first_bar"] = is_first
    return out


def generate_signals(df, sma_period, rv_win, rv_pct):
    ind = indicators(df, sma_period, rv_win, rv_pct)

    trend_ok = ind["close"] > ind["sma_regimen"]
    vol_ok = ind["rv_realizada"] <= ind["rv_umbral"]

    entries = ind["is_session_last_bar"] & trend_ok & vol_ok
    exits = ind["is_session_first_bar"]

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits