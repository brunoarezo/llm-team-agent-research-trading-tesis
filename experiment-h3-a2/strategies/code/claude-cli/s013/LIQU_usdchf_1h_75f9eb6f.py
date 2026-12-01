import numpy as np
import pandas as pd

# Sesión europea fija: barras de 07:00 a 15:00 hora del servidor -> 9 barras horarias
# cerradas, seguidas por la barra del fixing a las 16:00. Estos límites son parte de
# la definición de la idea (no son parámetros libres).
EU_SESSION_BARS = 9          # 07,08,...,15 -> 9 barras horarias
FIXING_HOUR = 16
DAY_END_HOUR = 23            # corte forzoso de fin de día de negociación

PARAM_SPACE = {
    "k": (0.15, 0.60, "float"),            # multiplicador del rango EU para el umbral de entrada
    "n_hold": (1, 6, "int"),               # barras de permanencia tras el fixing
    "median_window": (10, 40, "int"),      # nº de sesiones para la mediana del rango EU
}


def _session_range(df, eu_session_bars=EU_SESSION_BARS):
    """Rango y centro de la sesión europea, calculados en cada barra usando
    únicamente las `eu_session_bars` barras cerradas ANTERIORES a la barra
    actual (shift(1) + rolling). En la barra del fixing (16:00) esto coincide
    exactamente con las barras 07:00-15:00 ya cerradas."""
    prev_high = df["high"].shift(1)
    prev_low = df["low"].shift(1)
    eu_high = prev_high.rolling(eu_session_bars, min_periods=eu_session_bars).max()
    eu_low = prev_low.rolling(eu_session_bars, min_periods=eu_session_bars).min()
    range_eu = eu_high - eu_low
    center_eu = (eu_high + eu_low) / 2.0
    return eu_high, eu_low, range_eu, center_eu


def _median_range_at_fixing(range_eu, fixing_mask, median_window):
    """Mediana móvil del rango EU calculada SOLO sobre las barras de fixing
    pasadas (incluida la actual), respetando el orden temporal, sin usar
    información de barras futuras."""
    range_at_fixing = range_eu.where(fixing_mask)
    sub = range_at_fixing.dropna()
    min_p = max(5, median_window // 2)
    sub_median = sub.rolling(median_window, min_periods=min_p).median()
    return sub_median.reindex(range_eu.index)


def indicators(df, k, n_hold, median_window):
    eu_high, eu_low, range_eu, center_eu = _session_range(df)
    fixing_mask = pd.Series(df.index.hour == FIXING_HOUR, index=df.index)

    median_range = _median_range_at_fixing(range_eu, fixing_mask, median_window)
    threshold = center_eu - k * range_eu

    out = pd.DataFrame(index=df.index)
    out["eu_high"] = eu_high
    out["eu_low"] = eu_low
    out["range_eu"] = range_eu
    out["center_eu"] = center_eu
    out["median_range_eu"] = median_range
    out["entry_threshold"] = threshold
    out["is_fixing_bar"] = fixing_mask.astype(float)
    out["dist_to_threshold"] = df["close"] - threshold
    return out


def generate_signals(df, k, n_hold, median_window):
    eu_high, eu_low, range_eu, center_eu = _session_range(df)
    fixing_mask = pd.Series(df.index.hour == FIXING_HOUR, index=df.index)

    median_range = _median_range_at_fixing(range_eu, fixing_mask, median_window)
    threshold = center_eu - k * range_eu

    cond_price = df["close"] < threshold
    cond_activity = range_eu > median_range

    entries = (fixing_mask & cond_price & cond_activity).fillna(False)

    # Valor de centro_eu "activo" mientras la posición sigue viva: se fija en la
    # barra de entrada y se propaga hacia adelante (causal, solo pasado->futuro
    # dentro del propio hold) durante como máximo n_hold barras adicionales.
    entry_center = center_eu.where(entries)
    active_center = entry_center.ffill(limit=n_hold)
    in_hold_window = active_center.notna()

    exit_recover = in_hold_window & (df["close"] >= active_center)
    exit_by_hold = entries.shift(n_hold, fill_value=False)

    day_end_mask = pd.Series(df.index.hour == DAY_END_HOUR, index=df.index)
    exit_day_end = in_hold_window & day_end_mask

    exits = (exit_recover | exit_by_hold | exit_day_end).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits