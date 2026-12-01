import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "k": (0.5, 4.0, "float"),                # umbral de entrada en desviaciones típicas
    "absorption_frac": (0.05, 0.6, "float"), # % mínimo del rango que absorbe la caída
    "n_horas": (1, 12, "int"),               # barras tras la apertura europea para salir
    "max_bars": (4, 30, "int"),              # tope máximo de barras en posición
    "window_sessions": (30, 170, "int"),     # nº de sesiones asiáticas completas para la std
}

# Horas de servidor asumidas ~UTC: Tokio abre sobre las 00:00, Fráncfort/Londres sobre las 07:00.
ASIAN_START_HOUR = 0
EUROPE_OPEN_HOUR = 7


def _bars_since(flag):
    """Nº de barras desde el último True en `flag` (0 en esa misma barra).
    Solo usa pasado: ffill nunca propaga hacia atrás en el tiempo."""
    idx = pd.Series(np.arange(len(flag)), index=flag.index, dtype="float64")
    marker = idx.where(flag.fillna(False), np.nan).ffill()
    return idx - marker  # NaN mientras no haya ocurrido ningún True previo


def _compute(df, k, absorption_frac, n_horas, max_bars, window_sessions):
    close, high, low = df["close"], df["high"], df["low"]

    hour = pd.Series(df.index.hour, index=df.index)
    is_asian = (hour >= ASIAN_START_HOUR) & (hour < EUROPE_OPEN_HOUR)

    prev_is_asian = is_asian.shift(1).fillna(False).astype(bool)
    session_start = is_asian & (~prev_is_asian)   # 1ª barra asiática de cada sesión
    session_end = (~is_asian) & prev_is_asian     # 1ª barra tras cerrarse la ventana asiática (apertura europea)

    session_id = session_start.cumsum()
    session_id = session_id.where(session_id > 0)  # NaN antes de la 1ª sesión observada

    # Retorno acumulado desde la apertura de la sesión asiática en curso hasta la barra actual.
    # transform('first') solo usa la barra más antigua del grupo, que siempre es <= barra actual: causal.
    session_open = close.groupby(session_id).transform("first")
    cum_return_asian = close / session_open - 1.0

    # Retorno FINAL de cada sesión asiática ya completada: el valor de cum_return_asian en la
    # última barra asiática (barra previa a la de apertura europea). shift(1) mira al pasado.
    finalized_return = cum_return_asian.shift(1).where(session_end)
    finalized_only = finalized_return.dropna()

    min_periods = max(10, window_sessions // 4)
    rolling_std_sparse = finalized_only.rolling(window_sessions, min_periods=min_periods).std()

    # Se reindexa a todo el df y se propaga hacia adelante (ffill = solo pasado -> no hay fuga):
    # cada barra ve la dispersión calculada con sesiones YA cerradas antes de ella, nunca la propia.
    session_std = rolling_std_sparse.reindex(df.index).ffill()
    entry_threshold = -k * session_std

    # Nivel de cierre inmediatamente anterior al inicio de cada sesión asiática, propagado causalmente.
    pre_session_ref = close.shift(1).where(session_start)
    pre_session_level = pre_session_ref.reindex(df.index).ffill()

    rng = (high - low).replace(0.0, np.nan)
    absorption_ratio = (close - low) / rng

    bars_since_eu_open = _bars_since(session_end)

    return {
        "is_asian": is_asian,
        "session_end": session_end,
        "cum_return_asian": cum_return_asian,
        "session_std": session_std,
        "entry_threshold": entry_threshold,
        "absorption_ratio": absorption_ratio,
        "pre_session_level": pre_session_level,
        "bars_since_eu_open": bars_since_eu_open,
    }


def indicators(df, k, absorption_frac, n_horas, max_bars, window_sessions):
    c = _compute(df, k, absorption_frac, n_horas, max_bars, window_sessions)
    return pd.DataFrame(
        {
            "is_asian": c["is_asian"].astype(int),
            "cum_return_asian": c["cum_return_asian"],
            "session_std": c["session_std"],
            "entry_threshold": c["entry_threshold"],
            "absorption_ratio": c["absorption_ratio"],
            "pre_session_level": c["pre_session_level"],
            "bars_since_eu_open": c["bars_since_eu_open"],
        },
        index=df.index,
    )


def generate_signals(df, k, absorption_frac, n_horas, max_bars, window_sessions):
    c = _compute(df, k, absorption_frac, n_horas, max_bars, window_sessions)

    entries = (
        c["is_asian"]
        & (c["cum_return_asian"] < c["entry_threshold"])
        & (c["absorption_ratio"] > absorption_frac)
    ).fillna(False)

    bars_since_entry = _bars_since(entries)

    time_exit = (c["bars_since_eu_open"] == n_horas)
    recovery_exit = (df["close"] >= c["pre_session_level"])
    max_bars_exit = (bars_since_entry >= max_bars)

    exits = (time_exit | recovery_exit | max_bars_exit).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits