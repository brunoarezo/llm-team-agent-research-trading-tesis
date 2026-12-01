import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_sessions": (5, 40, "int"),   # nº de sesiones (y barras de ATR) usadas como referencia histórica
    "m_sma": (5, 50, "int"),        # periodo de la media móvil de cierre (filtro de tendencia)
    "hold_bars": (1, 8, "int"),     # barras que se mantiene la posición tras el cierre japonés
    "stop_atr": (0.5, 4.0, "float"),# múltiplo de ATR para el stop de emergencia
}


def _session_building_blocks(df, n_sessions):
    """Calcula, de forma puramente causal, el bloque de la sesión japonesa
    (fecha, rango intradía acumulado y marca del bar de cierre) y el
    rango de referencia (mediana de las N sesiones previas, excluyendo la actual)."""
    session_date = df.index.normalize()

    # Hora de cierre declarada de la sesión: se infiere como la hora-del-día
    # máxima que aparece en la rejilla horaria del propio calendario de barras
    # (dato de calendario/horario, no de precio futuro).
    hour = df.index.hour
    close_hour = hour.max()
    is_close_bar = pd.Series(hour == close_hour, index=df.index)

    # Rango intradía acumulado dentro de cada sesión (usa solo barras ya
    # cerradas de la sesión en curso, sin mirar sesiones futuras).
    sess_high = df.groupby(session_date)["high"].cummax()
    sess_low = df.groupby(session_date)["low"].cummin()
    running_range = sess_high - sess_low

    # Rango final de la sesión, materializado únicamente en el bar de cierre.
    session_range_at_close = running_range.where(is_close_bar)

    # Serie a nivel de sesión (una fila por día, solo en los bares de cierre).
    session_range_daily = session_range_at_close.dropna()

    # Mediana de las N sesiones previas, EXCLUYENDO la sesión actual:
    # shift(1) aquí es un desplazamiento hacia adelante (positivo) sobre la
    # serie de sesiones ya cerradas -> no introduce información futura.
    baseline_daily = (
        session_range_daily
        .rolling(window=n_sessions, min_periods=n_sessions)
        .median()
        .shift(1)
    )

    range_baseline = pd.Series(np.nan, index=df.index)
    range_baseline.loc[baseline_daily.index] = baseline_daily.values

    return is_close_bar, running_range, session_range_at_close, range_baseline


def indicators(df, n_sessions, m_sma, hold_bars, stop_atr):
    is_close_bar, running_range, session_range_at_close, range_baseline = (
        _session_building_blocks(df, n_sessions)
    )

    sma_close = df["close"].rolling(window=m_sma, min_periods=m_sma).mean()

    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=n_sessions, min_periods=n_sessions).mean()
    atr_pct = atr / df["close"]

    # Señal preliminar de entrada (misma lógica que generate_signals, para
    # poder exponer el precio de entrada y el retorno acumulado como
    # diagnóstico continuo).
    cond_calma = is_close_bar & (session_range_at_close < range_baseline)
    cond_tendencia = df["close"] > sma_close
    raw_entries = cond_calma & cond_tendencia

    exits_hold = raw_entries.shift(hold_bars, fill_value=False)
    in_position = (
        raw_entries.astype(int).cumsum() - exits_hold.astype(int).cumsum()
    ) > 0

    entry_price = df["close"].where(raw_entries).ffill()
    cum_return_since_entry = (df["close"] / entry_price) - 1.0
    stop_threshold = -stop_atr * atr_pct

    out = pd.DataFrame(index=df.index)
    out["is_close_bar"] = is_close_bar.astype(int)
    out["session_range"] = running_range
    out["range_baseline"] = range_baseline
    out["sma_close"] = sma_close
    out["atr"] = atr
    out["atr_pct"] = atr_pct
    out["entry_price"] = entry_price
    out["cum_return_since_entry"] = cum_return_since_entry
    out["stop_threshold"] = stop_threshold
    out["in_position"] = in_position.astype(int)
    return out


def generate_signals(df, n_sessions, m_sma, hold_bars, stop_atr):
    is_close_bar, running_range, session_range_at_close, range_baseline = (
        _session_building_blocks(df, n_sessions)
    )

    sma_close = df["close"].rolling(window=m_sma, min_periods=m_sma).mean()

    # Condición 1: la sesión japonesa que acaba de cerrar tuvo un rango
    # "normal" (por debajo de la mediana reciente) -> ausencia de dislocación.
    cond_calma = is_close_bar & (session_range_at_close < range_baseline)

    # Condición 2: el cierre de esa sesión está por encima de la media móvil
    # de M barras del cierre (filtro de tendencia).
    cond_tendencia = df["close"] > sma_close

    entries = (cond_calma & cond_tendencia).fillna(False)

    # Salida programada: hold_bars barras después de la entrada, cubriendo
    # la ventana de cierre a reapertura. shift(hold_bars) con hold_bars > 0
    # es un desplazamiento hacia adelante (causal), no una mirada al futuro.
    exits_hold = entries.shift(hold_bars, fill_value=False)

    # Estado de posición nominal (entre entrada y salida programada),
    # calculado solo con información pasada/presente (cumsum causal).
    in_position = (
        entries.astype(int).cumsum() - exits_hold.astype(int).cumsum()
    ) > 0

    # ATR de N barras para el stop de emergencia.
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=n_sessions, min_periods=n_sessions).mean()
    atr_pct = atr / df["close"]

    entry_price = df["close"].where(entries).ffill()
    cum_return_since_entry = (df["close"] / entry_price) - 1.0

    stop_exit = in_position & (cum_return_since_entry < (-stop_atr * atr_pct))
    stop_exit = stop_exit.fillna(False)

    exits = (exits_hold | stop_exit).fillna(False)

    return entries.astype(bool), exits.astype(bool)