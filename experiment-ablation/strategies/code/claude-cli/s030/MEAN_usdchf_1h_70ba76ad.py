import pandas as pd
import numpy as np

# --- Constantes de metodología (no son libres: fijan la definición de las
# sesiones horarias del USDCHF y no se optimizan) ---
ASIAN_CLOSE_HOUR = 6      # hora de servidor en la que se considera cerrado el tramo asiático
NY_CLOSE_LAG_BARS = 8     # nº de barras de 1h entre el cierre de NY (~22:00) y el cierre asiático (~06:00)
ASIAN_WINDOW_BARS = 9     # nº de barras de 1h que cubre la sesión asiática (22:00..06:00 inclusive)
LOOKBACK_SESSIONS = 20    # nº de sesiones asiáticas históricas usadas para std/rango medio

PARAM_SPACE = {
    "k": (0.5, 2.5, "float"),            # múltiplo de la desviación típica del retorno asiático para disparar la entrada
    "n": (2, 8, "int"),                  # barras de 1h que se mantiene la posición tras el cierre asiático
    "range_mult": (1.0, 2.5, "float"),   # rango asiático máximo permitido, en múltiplos del rango medio de 20 sesiones
    "stop_mult": (0.5, 2.5, "float"),    # stop, en múltiplos del rango asiático medio de 20 sesiones
    "target_frac": (0.2, 0.8, "float"),  # fracción del desplazamiento asiático que se exige recuperar para salir antes
}


def _session_stats(df, k, range_mult):
    """Calcula, sin usar información futura, los indicadores continuos ligados
    a la sesión asiática: retorno acumulado desde el cierre de NY, rango
    asiático, y sus estadísticos históricos (20 sesiones previas, excluyendo
    la sesión en curso)."""
    hour = df.index.hour
    is_close = pd.Series(hour == ASIAN_CLOSE_HOUR, index=df.index)

    # Retorno acumulado desde el cierre de Nueva York hasta la barra actual
    ret_since_ny = df["close"] / df["close"].shift(NY_CLOSE_LAG_BARS) - 1.0

    # Rango de la sesión asiática (high-low) usando solo barras ya cerradas
    sess_high = df["high"].rolling(ASIAN_WINDOW_BARS).max()
    sess_low = df["low"].rolling(ASIAN_WINDOW_BARS).min()
    asian_range = sess_high - sess_low

    # Subconjunto ordenado cronológicamente con solo las barras de cierre asiático
    close_idx = df.index[is_close.to_numpy()]
    ret_at_close = ret_since_ny.loc[close_idx]
    range_at_close = asian_range.loc[close_idx]

    # Estadísticos calculados SOLO con sesiones previas (shift(1) excluye la actual)
    ret_std_hist = ret_at_close.rolling(LOOKBACK_SESSIONS).std().shift(1)
    range_avg_hist = range_at_close.rolling(LOOKBACK_SESSIONS).mean().shift(1)

    ret_std_full = ret_std_hist.reindex(df.index)
    range_avg_full = range_avg_hist.reindex(df.index)

    entry_threshold = -k * ret_std_full
    range_limit = range_mult * range_avg_full

    return is_close, ret_since_ny, asian_range, ret_std_full, range_avg_full, entry_threshold, range_limit


def indicators(df, k, n, range_mult, stop_mult, target_frac):
    (is_close, ret_since_ny, asian_range, ret_std_full,
     range_avg_full, entry_threshold, range_limit) = _session_stats(df, k, range_mult)

    out = pd.DataFrame(index=df.index)
    out["is_asian_close"] = is_close.astype(float)
    out["ret_since_ny"] = ret_since_ny
    out["asian_range"] = asian_range
    out["ret_std_hist"] = ret_std_full
    out["range_avg_hist"] = range_avg_full
    out["entry_threshold"] = entry_threshold
    out["range_limit"] = range_limit
    # Niveles hipotéticos de objetivo/stop si se entrase en la barra actual,
    # expuestos como valores continuos para poder auditar los parámetros
    # stop_mult y target_frac (la ruta real de la operación se decide en
    # generate_signals porque depende de la trayectoria posterior).
    out["hypothetical_target"] = df["close"] * (1.0 + target_frac * ret_since_ny.abs())
    out["hypothetical_stop"] = df["close"] - stop_mult * range_avg_full
    out["max_hold_bars"] = float(n)
    return out


def generate_signals(df, k, n, range_mult, stop_mult, target_frac):
    (is_close, ret_since_ny, asian_range, ret_std_full,
     range_avg_full, entry_threshold, range_limit) = _session_stats(df, k, range_mult)

    close = df["close"].to_numpy()
    high = df["high"].to_numpy()
    low = df["low"].to_numpy()

    is_close_arr = is_close.to_numpy()
    ret_since_ny_arr = ret_since_ny.to_numpy()
    asian_range_arr = asian_range.to_numpy()
    ret_std_arr = ret_std_full.to_numpy()
    range_avg_arr = range_avg_full.to_numpy()
    entry_threshold_arr = entry_threshold.to_numpy()
    range_limit_arr = range_limit.to_numpy()

    n_bars = len(df)
    # Arrays nuevos y escribibles: nunca se muta la vista/.values de una
    # Series existente, lo que evita el "assignment destination is read-only".
    entries = np.zeros(n_bars, dtype=bool)
    exits = np.zeros(n_bars, dtype=bool)

    max_hold = int(round(n))

    in_position = False
    stop_price = 0.0
    target_price = 0.0
    bars_held = 0

    for i in range(n_bars):
        if not in_position:
            if (
                is_close_arr[i]
                and not np.isnan(ret_since_ny_arr[i])
                and not np.isnan(entry_threshold_arr[i])
                and not np.isnan(asian_range_arr[i])
                and not np.isnan(range_limit_arr[i])
                and not np.isnan(range_avg_arr[i])
                and ret_since_ny_arr[i] < entry_threshold_arr[i]
                and asian_range_arr[i] <= range_limit_arr[i]
            ):
                entries[i] = True
                in_position = True
                entry_price = close[i]
                move = abs(ret_since_ny_arr[i])
                target_price = entry_price * (1.0 + target_frac * move)
                stop_price = entry_price - stop_mult * range_avg_arr[i]
                bars_held = 0
        else:
            bars_held += 1
            hit_stop = low[i] <= stop_price
            hit_target = high[i] >= target_price
            timed_out = bars_held >= max_hold
            if hit_stop or hit_target or timed_out:
                exits[i] = True
                in_position = False

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits