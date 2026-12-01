import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_overnight": (4, 16, "int"),      # barras 1h desde el cierre americano hasta la apertura europea
    "k_std": (0.5, 3.0, "float"),       # múltiplo de la desviación típica nocturna exigido para entrar
    "n_sessions_std": (15, 70, "int"),  # nº de sesiones previas usadas para estimar la volatilidad nocturna
    "hold_hours": (2, 14, "int"),       # horas máximas de permanencia en la posición (stop por tiempo)
}

EUROPE_OPEN_HOUR = 7  # barra 07:00-08:00 hora del servidor = apertura europea


def _session_features(df, n_overnight, n_sessions_std):
    """Calcula, de forma causal, el retorno nocturno, su umbral de volatilidad
    y el nivel de referencia (cierre americano previo) para cada barra."""
    close = df["close"]

    # Retorno acumulado desde n_overnight barras atrás (cierre americano aprox.)
    # hasta la barra actual. Estrictamente causal: solo usa datos pasados.
    prev_close_level = close.shift(n_overnight)
    overnight_return = close / prev_close_level - 1.0

    is_open_bar = pd.Series(df.index.hour == EUROPE_OPEN_HOUR, index=df.index)

    # Serie de retornos nocturnos, uno por sesión, solo en las barras de apertura.
    overnight_at_open = overnight_return.where(is_open_bar)
    per_session = overnight_at_open.dropna()

    min_periods = max(5, n_sessions_std // 2)
    # shift(1): la desviación típica de "hoy" nunca incluye el retorno de "hoy".
    session_std = per_session.rolling(n_sessions_std, min_periods=min_periods).std().shift(1)

    # Se propaga hacia adelante (solo con información ya conocida) para tener
    # un valor de umbral disponible en cada barra de apertura posterior.
    session_std_full = session_std.reindex(df.index).ffill()

    return overnight_return, session_std_full, prev_close_level, is_open_bar


def indicators(df, n_overnight, k_std, n_sessions_std, hold_hours):
    overnight_return, session_std, prev_close_level, is_open_bar = _session_features(
        df, n_overnight, n_sessions_std
    )

    threshold = k_std * session_std

    out = pd.DataFrame(index=df.index)
    out["overnight_return"] = overnight_return
    out["session_std"] = session_std
    out["threshold"] = threshold
    out["prev_close_level"] = prev_close_level
    out["is_open_bar"] = is_open_bar.astype(float)
    return out


def generate_signals(df, n_overnight, k_std, n_sessions_std, hold_hours):
    ind = indicators(df, n_overnight, k_std, n_sessions_std, hold_hours)

    overnight_return = ind["overnight_return"]
    threshold = ind["threshold"]
    prev_close_level = ind["prev_close_level"]
    is_open_bar = ind["is_open_bar"].astype(bool)

    valid_threshold = threshold.notna()

    entries = (
        is_open_bar
        & valid_threshold
        & (overnight_return < 0)
        & (overnight_return.abs() > threshold)
    )
    entries = entries.fillna(False)

    hold_hours = int(hold_hours)

    # Salida por tiempo: exactamente hold_hours barras después de cada entrada.
    # Usar shift() sobre la propia señal de entrada es causal: en la barra t solo
    # se pregunta si hubo una entrada en t - hold_hours, sin mirar al futuro.
    time_exit = entries.shift(hold_hours, fill_value=False)

    # Salida anticipada: el precio recupera el nivel del cierre americano previo
    # que se usó como referencia en la entrada. Se propaga ese nivel hacia
    # adelante únicamente durante la ventana de la operación (limit=hold_hours).
    entry_level = prev_close_level.where(entries)
    entry_level_ffill = entry_level.ffill(limit=hold_hours)

    recovery_exit = entry_level_ffill.notna() & (df["close"] >= entry_level_ffill)
    recovery_exit = recovery_exit & ~entries  # no cerrar en la misma barra de entrada
    recovery_exit = recovery_exit.fillna(False)

    exits = (time_exit | recovery_exit).fillna(False)

    return entries, exits