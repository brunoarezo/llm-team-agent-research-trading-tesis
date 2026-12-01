import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_ma": (10, 60, "int"),
    "session_start_hour": (9, 10, "int"),
    "session_end_hour": (15, 16, "int"),
}


def _session_id(index):
    # Un id de sesión por día de calendario (barras de sesión regular US ya vienen filtradas).
    return index.normalize()


def indicators(df, trend_ma, session_start_hour, session_end_hour):
    idx = df.index
    session = _session_id(idx)

    # Cierre diario reconstruido: último close observado de cada sesión, conocido
    # solo a partir de que esa sesión termina (se usa con shift(1) más abajo).
    daily_close = df.groupby(session)["close"].last()
    daily_sma = daily_close.rolling(trend_ma, min_periods=trend_ma).mean()

    # Mapeamos el filtro de régimen a cada barra usando el cierre diario y la SMA
    # del día anterior (shift(1)): nunca se usa el cierre del día en curso.
    prev_daily_close = daily_close.shift(1)
    prev_daily_sma = daily_sma.shift(1)
    regime_ok_by_session = (prev_daily_close > prev_daily_sma)

    regime_ok = session.map(regime_ok_by_session).fillna(False).astype(bool)
    regime_ok = pd.Series(regime_ok, index=idx)

    # Retorno acumulado de la sesión hasta la barra actual (solo pasado dentro
    # de la sesión): close actual vs open de la primera barra de esa sesión.
    session_open = df.groupby(session)["open"].transform("first")
    session_return = df["close"] - session_open

    # Hora de cada barra, para ubicar la penúltima y última barra de la sesión
    # sin mirar hacia adelante: se calcula por conteo de barras transcurridas
    # dentro de la sesión (posición ascendente), no por conteo desde el final.
    bar_position = df.groupby(session).cumcount()
    # Número total de barras esperado en la sesión regular según las horas dadas.
    # Se usa únicamente como referencia estática de calendario (no depende de
    # datos futuros del propio día): horas de sesión configuradas por el usuario.
    expected_bars = max(int(session_end_hour - session_start_hour), 1)

    # Posición de la penúltima y última barra contando desde el inicio,
    # conocida de antemano por el calendario de sesión (no requiere ver el
    # final real de los datos): penúltima = expected_bars-2, última = expected_bars-1.
    is_second_last_bar = (bar_position == (expected_bars - 2))
    is_last_bar = (bar_position == (expected_bars - 1))

    out = pd.DataFrame(index=idx)
    out["session_return"] = session_return
    out["regime_ok"] = regime_ok.astype(float)
    out["bar_position"] = bar_position.astype(float)
    out["is_second_last_bar"] = is_second_last_bar.astype(float)
    out["is_last_bar"] = is_last_bar.astype(float)
    out["prev_daily_close"] = session.map(prev_daily_close).astype(float)
    out["prev_daily_sma"] = session.map(prev_daily_sma).astype(float)
    return out


def generate_signals(df, trend_ma, session_start_hour, session_end_hour):
    ind = indicators(df, trend_ma, session_start_hour, session_end_hour)

    session_negative = ind["session_return"] < 0
    regime_ok = ind["regime_ok"] > 0.5

    entries = (ind["is_second_last_bar"] > 0.5) & session_negative & regime_ok
    exits = ind["is_last_bar"] > 0.5

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits