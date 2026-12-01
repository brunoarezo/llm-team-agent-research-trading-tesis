import pandas as pd

# Horas (en la referencia horaria del índice) en las que puede caer el cierre
# de la sesión de contado americana (16:00 hora de Nueva York). Se listan las
# dos horas posibles en UTC para cubrir el cambio de horario de verano/invierno
# (EDT/EST). Es un dato de calendario fijo, no un parámetro libre: no depende
# de ningún valor futuro de precio ni de estadísticos de la serie completa,
# solo de la marca temporal de la propia barra que ya cerró.
CASH_CLOSE_HOURS = (20, 21)

PARAM_SPACE = {
    "ma_n": (5, 60, "int"),        # nº de sesiones (cierres diarios) de la media larga
    "ret_min": (0.005, 0.05, "float"),  # caída máxima tolerada del día para entrar
    "hold_bars": (6, 40, "int"),   # barras de 1h que se mantiene la posición overnight
}


def _session_close_series(df):
    """Serie (índice = timestamps de las barras de cierre de contado) con el
    close de cada barra que coincide con el cierre de la sesión de contado.
    No usa nada posterior a la propia barra: solo filtra por la hora de su
    propio timestamp."""
    is_close_bar = df.index.hour.isin(CASH_CLOSE_HOURS)
    session_close_raw = df["close"].where(is_close_bar)
    return is_close_bar, session_close_raw


def indicators(df, ma_n, ret_min, hold_bars):
    close = df["close"]

    is_close_bar, session_close_raw = _session_close_series(df)

    # Serie compacta solo con los cierres de sesión, en orden cronológico.
    session_close = session_close_raw.dropna()

    # Media móvil simple sobre las últimas ma_n sesiones (incluida la actual),
    # y cierre de la sesión anterior: ambos usan exclusivamente información
    # ya conocida en el momento de cada cierre de sesión (rolling y shift(1)
    # miran hacia atrás, nunca hacia adelante).
    sma_session = session_close.rolling(window=ma_n, min_periods=ma_n).mean()
    prev_session_close = session_close.shift(1)
    session_return = session_close / prev_session_close - 1.0

    # Se reexpanden al índice horario completo. Fuera de las barras de cierre
    # quedan en NaN: no se rellenan hacia adelante ni hacia atrás, por lo que
    # no se introduce ninguna información futura.
    sma_session_full = sma_session.reindex(df.index)
    session_return_full = session_return.reindex(df.index)

    out = pd.DataFrame(index=df.index)
    out["is_close_bar"] = is_close_bar.astype(float)
    out["session_close"] = session_close_raw
    out["sma_session_close"] = sma_session_full
    out["session_return"] = session_return_full
    out["close_vs_sma"] = close - sma_session_full
    return out


def generate_signals(df, ma_n, ret_min, hold_bars):
    ind = indicators(df, ma_n, ret_min, hold_bars)

    is_close_bar = ind["is_close_bar"] > 0.5
    trend_ok = df["close"] > ind["sma_session_close"]
    ret_ok = ind["session_return"] > -ret_min

    entries = (is_close_bar & trend_ok & ret_ok).fillna(False).astype(bool)

    # Salida incondicional hold_bars barras después de cada entrada. shift()
    # con desplazamiento positivo solo mira hacia atrás en el tiempo: el
    # valor de exits en la barra t es el valor de entries en la barra
    # t - hold_bars, así que no se usa ninguna barra futura.
    exits = entries.shift(hold_bars).fillna(False).astype(bool)

    return entries, exits