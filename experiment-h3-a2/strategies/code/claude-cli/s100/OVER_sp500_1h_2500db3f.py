import pandas as pd
import numpy as np

PARAM_SPACE = {
    "close_hour": (18, 23, "int"),   # hora (0-23) de la barra que cierra la sesión de contado USA
    "open_hour": (12, 17, "int"),    # hora (0-23) de la barra de reapertura de la sesión USA
    "n_trend": (10, 60, "int"),      # nº de cierres (uno por día, en close_hour) para la SMA de tendencia
    "hold_max": (2, 12, "int"),      # nº máximo de barras en posición si no aparece la barra de apertura
}


def _session_close_and_sma(df, close_hour, n_trend):
    """Serie de cierres solo en las barras de cierre de sesión, y su SMA causal."""
    idx_hour = df.index.hour
    is_close_bar = idx_hour == close_hour

    # Cierre de la barra que cierra la sesión (NaN en el resto de barras)
    session_close = df["close"].where(is_close_bar)

    # SMA calculada únicamente sobre la subserie de cierres de sesión (una obs./día),
    # usando solo observaciones pasadas y la actual -> sin fuga de información futura.
    session_close_values = session_close.dropna()
    sma_on_sessions = session_close_values.rolling(window=n_trend, min_periods=n_trend).mean()

    # Se reindexa al índice horario completo; el ffill solo propaga hacia delante
    # el último valor ya conocido (nunca hacia atrás), por lo que no introduce futuro.
    sma_trend = sma_on_sessions.reindex(df.index).ffill()
    session_close_ffill = session_close.ffill()

    return is_close_bar, session_close_ffill, sma_trend


def indicators(df, close_hour, open_hour, n_trend, hold_max):
    is_close_bar, session_close_ffill, sma_trend = _session_close_and_sma(df, close_hour, n_trend)
    idx_hour = df.index.hour
    is_open_bar = idx_hour == open_hour

    out = pd.DataFrame(index=df.index)
    out["is_close_bar"] = is_close_bar.astype(float)
    out["is_open_bar"] = is_open_bar.astype(float)
    out["session_close"] = session_close_ffill
    out["sma_trend"] = sma_trend
    out["trend_diff"] = session_close_ffill - sma_trend
    return out


def generate_signals(df, close_hour, open_hour, n_trend, hold_max):
    idx_hour = df.index.hour
    is_close_bar = idx_hour == close_hour
    is_open_bar = idx_hour == open_hour

    _, _, sma_trend = _session_close_and_sma(df, close_hour, n_trend)

    trend_up = df["close"] > sma_trend
    has_trend = sma_trend.notna()

    # Entrada: barra de cierre de sesión con tendencia de medio plazo alcista.
    entries = (is_close_bar & trend_up & has_trend).fillna(False)

    # Identificador de posición: se incrementa en cada entrada.
    entry_id = entries.cumsum()

    # Nº de barras transcurridas desde la última entrada (0 en la propia barra de entrada).
    bars_since_entry = df.groupby(entry_id).cumcount()

    # Ya hubo al menos una entrada previa (evita señales espurias al inicio de la serie).
    after_first_entry = entry_id > 0

    # Salida natural: primera barra de reapertura de sesión tras haber entrado.
    natural_exit = is_open_bar & after_first_entry

    # Salida forzosa: si no aparece la barra de apertura en hold_max barras.
    forced_exit = after_first_entry & (bars_since_entry == hold_max)

    exits = (natural_exit | forced_exit).fillna(False)

    return entries, exits