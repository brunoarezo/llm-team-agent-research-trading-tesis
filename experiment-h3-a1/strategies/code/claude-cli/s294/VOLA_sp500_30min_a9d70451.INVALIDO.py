import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "dia_min": (0.1, 1.5, "float"),
    "trend_n": (20, 200, "int"),
    "salida_n": (1, 10, "int"),
    "stop_atr": (0.5, 3.0, "float"),
}

# Fracción fija del rango de sesión que define "cuartil inferior" (no es
# parámetro libre: fijarla evita un sexto grado de libertad, pero conserva
# la lógica del contrato).
_POS_FRAC = 0.30


def _session_context(df, atr_n):
    """Calcula, sin usar información futura, el contexto de sesión diaria
    (open/high/low/close de cada sesión, ATR diario conocido al INICIO de
    cada sesión, y mapeos por día previo / día previo al previo)."""
    session_date = pd.Series(df.index.date, index=df.index)

    daily_open = df.groupby(session_date)["open"].first()
    daily_high = df.groupby(session_date)["high"].max()
    daily_low = df.groupby(session_date)["low"].min()
    daily_close = df.groupby(session_date)["close"].last()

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

    # ATR conocido al abrir cada sesión = ATR calculado con datos hasta el
    # día anterior (nunca con el día en curso).
    atr_known_at_open = atr_daily.shift(1)
    # low de la sesión anterior (para el stop) y close de dos sesiones atrás
    # (referencia "sesión previa a la de señal") conocidos al abrir cada sesión.
    low_prev_session = daily_low.shift(1)
    close_two_sessions_ago = daily_close.shift(2)

    atr_bar = session_date.map(atr_known_at_open)
    low_prev_session_bar = session_date.map(low_prev_session)
    close_two_back_bar = session_date.map(close_two_sessions_ago)

    session_open_bar = df.groupby(session_date)["open"].transform("first")
    session_high_cum = df.groupby(session_date)["high"].cummax()
    session_low_cum = df.groupby(session_date)["low"].cummin()
    bar_count_in_session = df.groupby(session_date).cumcount() + 1
    new_session = session_date.ne(session_date.shift(1))

    return {
        "session_date": session_date,
        "atr_bar": atr_bar,
        "low_prev_session_bar": low_prev_session_bar,
        "close_two_back_bar": close_two_back_bar,
        "session_open_bar": session_open_bar,
        "session_high_cum": session_high_cum,
        "session_low_cum": session_low_cum,
        "bar_count_in_session": bar_count_in_session,
        "new_session": new_session,
    }


def indicators(df, atr_n, dia_min, trend_n, salida_n, stop_atr):
    ctx = _session_context(df, atr_n)

    dia_score = (df["close"] - ctx["session_open_bar"]) / ctx["atr_bar"]
    rango_sesion = ctx["session_high_cum"] - ctx["session_low_cum"]
    pos_en_rango = (df["close"] - ctx["session_low_cum"]) / rango_sesion.replace(0, np.nan)
    umbral_cuartil = ctx["session_low_cum"] + _POS_FRAC * rango_sesion
    sma_trend = df["close"].rolling(trend_n, min_periods=trend_n).mean()
    stop_price = ctx["low_prev_session_bar"] - stop_atr * ctx["atr_bar"]

    out = pd.DataFrame(index=df.index)
    out["dia_score"] = dia_score
    out["pos_en_rango"] = pos_en_rango
    out["umbral_cuartil"] = umbral_cuartil
    out["sma_trend"] = sma_trend
    out["atr_bar"] = ctx["atr_bar"]
    out["stop_price"] = stop_price
    out["close_two_back_bar"] = ctx["close_two_back_bar"]
    out["bar_count_in_session"] = ctx["bar_count_in_session"]
    out["new_session"] = ctx["new_session"].astype(float)
    return out


def generate_signals(df, atr_n, dia_min, trend_n, salida_n, stop_atr):
    ctx = _session_context(df, atr_n)

    dia_score = (df["close"] - ctx["session_open_bar"]) / ctx["atr_bar"]
    rango_sesion = ctx["session_high_cum"] - ctx["session_low_cum"]
    umbral_cuartil = ctx["session_low_cum"] + _POS_FRAC * rango_sesion
    sma_trend = df["close"].rolling(trend_n, min_periods=trend_n).mean()

    cond_a = dia_score < -dia_min
    cond_b = df["close"] < umbral_cuartil
    cond_c = df["close"] > sma_trend

    raw_signal = (cond_a & cond_b & cond_c).fillna(False)

    # La señal se evalúa en el último tramo de la sesión bajista; se dispara
    # de verdad en la primera barra de la sesión siguiente (shift(1) trae el
    # resultado de la barra anterior, dato ya conocido, sin usar el futuro).
    entries = ctx["new_session"] & raw_signal.shift(1).fillna(False)

    time_exit = ctx["bar_count_in_session"] == salida_n
    stop_price = ctx["low_prev_session_bar"] - stop_atr * ctx["atr_bar"]
    stop_hit = (df["close"] < stop_price).fillna(False)
    recover_hit = (df["close"] > ctx["close_two_back_bar"]).fillna(False)

    exits = (time_exit | stop_hit | recover_hit).fillna(False)

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits