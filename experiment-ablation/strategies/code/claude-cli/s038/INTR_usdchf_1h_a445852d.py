import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_sessions": (10, 40, "int"),      # sesiones usadas para ATR diario y mediana de volumen
    "k_entry": (0.5, 2.0, "float"),     # umbral de retorno normalizado para entrar (k)
    "k_exit": (0.05, 0.6, "float"),     # nivel de recuperación normalizado para salir por objetivo
    "k_stop": (1.5, 4.0, "float"),      # nivel de stop en unidades normalizadas
}


def _build_components(df, n_sessions):
    """Calcula, sin usar información futura, todas las series intermedias
    necesarias tanto para indicators() como para generate_signals()."""

    hour = pd.Series(df.index.hour, index=df.index)
    day_key = pd.Series(df.index.floor("D"), index=df.index)

    in_window = (hour >= 7) & (hour <= 14)

    # --- precio de apertura de la sesión europea: primer close tras las 07:00 ---
    open_mark = df["close"].where(hour == 7)
    session_open = open_mark.groupby(day_key).ffill()
    session_return = (df["close"] - session_open) / session_open

    # --- ATR diario (True Range) calculado SOLO con sesiones ya cerradas ---
    daily = df.resample("1D").agg({"high": "max", "low": "min", "close": "last"})
    daily = daily.dropna(subset=["close"])
    prev_close = daily["close"].shift(1)
    true_range = pd.concat(
        [
            daily["high"] - daily["low"],
            (daily["high"] - prev_close).abs(),
            (daily["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_daily_pct = (true_range / daily["close"]).rolling(
        n_sessions, min_periods=n_sessions
    ).mean()
    # shift(1): el ATR disponible al abrir el día D solo usa información de días < D
    atr_daily_pct_prev = atr_daily_pct.shift(1)
    atr_pct_hourly = atr_daily_pct_prev.reindex(day_key.values)
    atr_pct_hourly.index = df.index

    # fracción de día transcurrida desde la apertura de sesión (misma escala que el ATR diario)
    elapsed_hours = (hour - 6).clip(lower=1)
    fraction_of_day = elapsed_hours / 24.0
    denom = (atr_pct_hourly * fraction_of_day).replace(0.0, np.nan)
    normalized_return = session_return / denom

    # --- volumen de tics acumulado en la ventana 07:00-14:00 vs su mediana histórica ---
    window_volume = df["volume"].where(in_window, 0.0)
    cum_window_volume = window_volume.groupby(day_key).cumsum()

    daily_window_volume = window_volume.groupby(day_key).sum()
    volume_median_ref = daily_window_volume.rolling(
        n_sessions, min_periods=n_sessions
    ).median().shift(1)
    volume_median_hourly = volume_median_ref.reindex(day_key.values)
    volume_median_hourly.index = df.index

    return {
        "hour": hour,
        "in_window": in_window,
        "session_return": session_return,
        "atr_pct_hourly": atr_pct_hourly,
        "normalized_return": normalized_return,
        "cum_window_volume": cum_window_volume,
        "volume_median_hourly": volume_median_hourly,
    }


def indicators(df, n_sessions, k_entry, k_exit, k_stop):
    c = _build_components(df, n_sessions)
    out = pd.DataFrame(index=df.index)
    out["session_return"] = c["session_return"]
    out["atr_pct_hourly"] = c["atr_pct_hourly"]
    out["normalized_return"] = c["normalized_return"]
    out["cum_window_volume"] = c["cum_window_volume"]
    out["volume_median_hourly"] = c["volume_median_hourly"]
    out["entry_threshold"] = -k_entry
    out["exit_threshold"] = -k_exit
    out["stop_threshold"] = -k_stop
    return out


def generate_signals(df, n_sessions, k_entry, k_exit, k_stop):
    c = _build_components(df, n_sessions)

    hour = c["hour"]
    in_window = c["in_window"]
    normalized_return = c["normalized_return"]
    cum_window_volume = c["cum_window_volume"]
    volume_median_hourly = c["volume_median_hourly"]

    volume_ok = cum_window_volume >= volume_median_hourly

    entries = in_window & (normalized_return < -k_entry) & volume_ok

    time_exit = hour >= 21
    target_exit = normalized_return >= -k_exit
    stop_exit = normalized_return <= -k_stop

    exits = time_exit | target_exit | stop_exit

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits