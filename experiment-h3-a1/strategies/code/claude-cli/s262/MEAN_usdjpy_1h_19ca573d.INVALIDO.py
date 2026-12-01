import pandas as pd
import numpy as np

# --- Constantes estructurales de sesión (no son hiperparámetros: son horas de
# calendario del mercado FX en UTC, no un ajuste estadístico) ---
ASIA_START_HOUR = 0     # apertura aproximada de Tokio en UTC
EUROPE_OPEN_HOUR = 7     # apertura aproximada de Londres en UTC
ASIA_END_HOUR = (EUROPE_OPEN_HOUR - 1) % 24  # última hora de la ventana asiática

PARAM_SPACE = {
    "hist_n": (10, 60, "int"),        # nº de sesiones previas para estimar la sigma del retorno asiático
    "k_sigma": (0.5, 3.0, "float"),   # múltiplo de sigma exigido para considerar "exceso"
    "trend_n": (10, 60, "int"),       # longitud de la media rápida del filtro de carry
    "hold_bars": (4, 24, "int"),      # barras en posición (horizonte para cubrir la sesión europea)
    "stop_sigma": (1.0, 4.0, "float"),# distancia del stop en múltiplos de sigma
}


def _asian_window_series(df):
    """Reconstruye, barra a barra y sin usar información futura, el cierre previo
    al inicio de Tokio y el cierre de cierre de la ventana asiática, mediante
    marcadores puntuales propagados hacia delante con ffill (solo pasado)."""
    hour = df.index.hour
    close = df["close"]

    start_marker = pd.Series(
        np.where(hour == ASIA_START_HOUR, close.shift(1), np.nan), index=df.index
    )
    end_marker = pd.Series(
        np.where(hour == ASIA_END_HOUR, close, np.nan), index=df.index
    )

    asia_start_close = start_marker.ffill()
    asia_end_close = end_marker.ffill()
    is_signal_bar = pd.Series(hour == EUROPE_OPEN_HOUR, index=df.index)

    return asia_start_close, asia_end_close, is_signal_bar


def indicators(df, hist_n, k_sigma, trend_n, hold_bars, stop_sigma):
    close = df["close"]

    asia_start_close, asia_end_close, is_signal_bar = _asian_window_series(df)

    ratio = asia_end_close / asia_start_close
    asian_return = np.log(ratio.where(ratio > 0))
    asian_return = asian_return.replace([np.inf, -np.inf], np.nan)

    # Serie diaria (una observación por sesión, solo en la barra de señal),
    # y su desviación típica usando exclusivamente sesiones PREVIAS (shift(1)
    # antes del rolling) para no contaminar el umbral con el propio dato del día.
    daily_asian_return = asian_return.where(is_signal_bar)
    daily_values = daily_asian_return.dropna()
    hist_std_daily = daily_values.shift(1).rolling(hist_n, min_periods=hist_n).std()
    hist_std = hist_std_daily.reindex(df.index).ffill()

    sma_fast = close.rolling(trend_n, min_periods=trend_n).mean()
    sma_slow = close.rolling(2 * trend_n, min_periods=2 * trend_n).mean()

    z_asian = asian_return / hist_std
    stop_distance = stop_sigma * hist_std  # informativo, mismo sigma usado en la salida
    hold_bars_const = pd.Series(float(hold_bars), index=df.index)  # expone el parámetro

    out = pd.DataFrame(
        {
            "asian_return": asian_return,
            "asia_start_close": asia_start_close,
            "asia_end_close": asia_end_close,
            "hist_std": hist_std,
            "z_asian": z_asian,
            "sma_fast": sma_fast,
            "sma_slow": sma_slow,
            "stop_distance": stop_distance,
            "hold_bars_param": hold_bars_const,
            "is_signal_bar": is_signal_bar.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, hist_n, k_sigma, trend_n, hold_bars, stop_sigma):
    ind = indicators(df, hist_n, k_sigma, trend_n, hold_bars, stop_sigma)

    asian_return = ind["asian_return"]
    hist_std = ind["hist_std"]
    sma_fast = ind["sma_fast"]
    sma_slow = ind["sma_slow"]
    asia_start_close = ind["asia_start_close"]
    is_signal_bar = ind["is_signal_bar"] > 0.5

    direction_ok = asian_return < 0
    threshold_ok = asian_return.abs() > (k_sigma * hist_std)
    trend_ok = sma_fast > sma_slow

    raw_signal = (
        is_signal_bar
        & direction_ok
        & threshold_ok
        & trend_ok
        & hist_std.notna()
        & asian_return.notna()
        & sma_fast.notna()
        & sma_slow.notna()
    ).fillna(False).astype(bool)

    n = len(df)
    close = df["close"].to_numpy()
    open_ = df["open"].to_numpy()
    raw_arr = raw_signal.to_numpy()
    recovery_arr = asia_start_close.to_numpy()
    std_arr = hist_std.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_i = -1
    trade_recovery = np.nan
    trade_stop_level = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_i
            hit_recovery = (not np.isnan(trade_recovery)) and close[i] >= trade_recovery
            hit_stop = (not np.isnan(trade_stop_level)) and close[i] <= trade_stop_level
            hit_time = bars_held >= hold_bars

            if hit_recovery or hit_stop or hit_time:
                exits[i] = True
                in_position = False

        if not in_position:
            if raw_arr[i] and (i + 1) < n:
                entry_idx = i + 1
                entry_price = open_[entry_idx]
                std_val = std_arr[i]

                entries[entry_idx] = True
                in_position = True
                entry_i = entry_idx
                trade_recovery = recovery_arr[i]
                trade_stop_level = (
                    entry_price - stop_sigma * std_val if not np.isnan(std_val) else np.nan
                )

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits