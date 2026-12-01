import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Prima de volatilidad realizada por venta de la expansión de rango en el
# Nasdaq con anclaje al rango de apertura (Opening Range, OR).
#
# Horarios asumidos en UTC (el índice del DataFrame debe estar en UTC):
#   - Barras del OR: 13:30 y 14:00 (cierran a las 14:00 y 14:30 respectivamente)
#   - Ventana de entrada: desde 14:30 (inclusive) hasta 19:00 (exclusive)
#   - Cierre forzado de sesión: barra que abre a las 19:30 (cierra a las 20:00)
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "M": (10, 60, "int"),      # días previos cerrados para la mediana de R
    "e": (1.2, 3.0, "float"),  # multiplicador de expansión sobre R_med
    "p": (0.1, 1.0, "float"),  # fracción de R para la extensión bajista / stop
}


def _time_parts(df):
    idx = df.index
    return idx, idx.hour, idx.minute, idx.normalize()


def indicators(df, M, e, p):
    idx, hour, minute, day = _time_parts(df)

    # --- Barras que forman el rango de apertura (OR) ---
    is_or1 = (hour == 13) & (minute == 30)
    is_or2 = (hour == 14) & (minute == 0)
    or_mask = is_or1 | is_or2

    or_high_by_day = df.loc[or_mask, "high"].groupby(day[or_mask]).max()
    or_low_by_day = df.loc[or_mask, "low"].groupby(day[or_mask]).min()

    # --- Mediana histórica de R usando únicamente días previos cerrados ---
    daily_R = (or_high_by_day - or_low_by_day).sort_index()
    min_p = max(2, int(M // 3))
    R_med_by_day = daily_R.rolling(window=int(M), min_periods=min_p).median().shift(1)

    day_series = pd.Series(day, index=idx)
    or_high = day_series.map(or_high_by_day)
    or_low = day_series.map(or_low_by_day)
    or_mid = (or_high + or_low) / 2.0
    R = or_high - or_low
    R_med = day_series.map(R_med_by_day)

    # El OR de HOY solo se conoce a partir de que cierra su segunda barra
    # (14:30 UTC). Antes de eso, todo queda en NaN: no hay adelanto de datos.
    known_mask = (hour > 14) | ((hour == 14) & (minute >= 30))
    or_high = or_high.where(known_mask)
    or_low = or_low.where(known_mask)
    or_mid = or_mid.where(known_mask)
    R = R.where(known_mask)
    R_med = R_med.where(known_mask)

    expansion_ratio = R / R_med  # cuánto se expandió el OR de hoy vs la mediana histórica

    breach_level = or_low - p * R
    stop_level = or_low - 2.0 * p * R

    dist_low_to_breach = df["low"] - breach_level
    dist_close_to_mid = df["close"] - or_mid

    out = pd.DataFrame(index=idx)
    out["or_high"] = or_high
    out["or_low"] = or_low
    out["or_mid"] = or_mid
    out["R"] = R
    out["R_med"] = R_med
    out["expansion_ratio"] = expansion_ratio
    out["breach_level"] = breach_level
    out["stop_level"] = stop_level
    out["dist_low_to_breach"] = dist_low_to_breach
    out["dist_close_to_mid"] = dist_close_to_mid
    return out


def generate_signals(df, M, e, p):
    ind = indicators(df, M, e, p)
    idx, hour, minute, day = _time_parts(df)

    # Ventana de entrada: después de 14:30 UTC y antes de 19:00 UTC
    entry_time_mask = ((hour == 14) & (minute >= 30)) | ((hour >= 15) & (hour < 19))

    expansion = (ind["expansion_ratio"] > e).fillna(False)

    # Barra que extiende el precio por debajo del OR al menos p*R, dentro de
    # la ventana horaria y solo en días de expansión confirmada.
    low_breach = (df["low"] <= ind["breach_level"]) & expansion & entry_time_mask
    low_breach = low_breach.fillna(False)

    # La barra siguiente (dato ya conocido en el momento de evaluar la señal:
    # usamos el breach de la barra ANTERIOR, nunca de una barra futura) debe
    # cerrar por encima de su propia apertura -> primer signo de agotamiento.
    breach_prev = low_breach.shift(1).fillna(False)
    current_bull = df["close"] > df["open"]

    entries = (breach_prev & current_bull).fillna(False).astype(bool)

    # Salidas: recuperación del punto medio del OR, stop por debajo del OR
    # extendido, o cierre forzado de la sesión americana (barra 19:30 UTC).
    exit_mid = (df["close"] >= ind["or_mid"]).fillna(False)
    exit_stop = (df["low"] <= ind["stop_level"]).fillna(False)
    exit_session = (hour == 19) & (minute == 30)

    exits = (exit_mid | exit_stop | exit_session).fillna(False).astype(bool)

    return entries, exits