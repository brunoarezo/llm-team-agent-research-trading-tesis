import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "k_entry": (0.15, 0.50, "float"),     # distancia al centro del rango asiático, en fracción de R
    "n_sessions": (10, 40, "int"),        # nº de sesiones asiáticas previas para los umbrales
    "range_pct": (0.5, 0.9, "float"),     # percentil de R (sobre sesiones previas) que excluye noches con noticia
    "h_bars": (3, 12, "int"),             # barras máximas en la operación antes del cierre forzoso
    "k_exit": (0.10, 0.40, "float"),      # distancia bajo el mínimo asiático que invalida la tesis
}


def _asian_daily_aggregates(df):
    """Agrega por día la ventana asiática (barras con hour en 0..6, ambos incluidos,
    siendo la de las 06:00 UTC la última barra cerrada de la ventana)."""
    hour = df.index.hour
    date = df.index.normalize()

    asian_mask = (hour >= 0) & (hour <= 6)

    high_a = df["high"].where(asian_mask)
    low_a = df["low"].where(asian_mask)
    vol_a = df["volume"].where(asian_mask)

    asian_high_by_day = high_a.groupby(date).max()
    asian_low_by_day = low_a.groupby(date).min()
    asian_vol_by_day = vol_a.groupby(date).sum()

    asian_R_by_day = asian_high_by_day - asian_low_by_day
    asian_C_by_day = (asian_high_by_day + asian_low_by_day) / 2.0

    return date, hour, asian_high_by_day, asian_low_by_day, asian_vol_by_day, asian_R_by_day, asian_C_by_day


def indicators(df, k_entry, n_sessions, range_pct, h_bars, k_exit):
    date, hour, _, asian_low_by_day, asian_vol_by_day, asian_R_by_day, asian_C_by_day = _asian_daily_aggregates(df)

    # Umbrales calculados EXCLUSIVAMENTE con las N sesiones asiáticas anteriores ya cerradas:
    # shift(1) saca la sesión del día en curso de su propia ventana de comparación antes
    # de tomar la mediana / el percentil, para no usar información de la sesión que se evalúa.
    vol_threshold_by_day = (
        asian_vol_by_day.shift(1).rolling(n_sessions, min_periods=n_sessions).median()
    )
    range_threshold_by_day = (
        asian_R_by_day.shift(1).rolling(n_sessions, min_periods=n_sessions).quantile(range_pct)
    )

    reveal_mask = hour >= 6  # el agregado del día solo se conoce a partir de la barra de las 06:00 UTC

    R = date.map(asian_R_by_day).where(reveal_mask)
    C = date.map(asian_C_by_day).where(reveal_mask)
    asian_low = date.map(asian_low_by_day).where(reveal_mask)
    asian_vol = date.map(asian_vol_by_day).where(reveal_mask)
    vol_threshold = date.map(vol_threshold_by_day).where(reveal_mask)
    range_threshold = date.map(range_threshold_by_day).where(reveal_mask)

    R = pd.Series(R, index=df.index)
    C = pd.Series(C, index=df.index)
    asian_low = pd.Series(asian_low, index=df.index)
    asian_vol = pd.Series(asian_vol, index=df.index)
    vol_threshold = pd.Series(vol_threshold, index=df.index)
    range_threshold = pd.Series(range_threshold, index=df.index)

    entry_level = C - k_entry * R
    invalid_level = asian_low - k_exit * R

    out = pd.DataFrame(
        {
            "asian_R": R,
            "asian_C": C,
            "asian_low": asian_low,
            "asian_volume": asian_vol,
            "vol_threshold": vol_threshold,
            "range_threshold": range_threshold,
            "entry_level": entry_level,
            "invalid_level": invalid_level,
        },
        index=df.index,
    )
    return out


def generate_signals(df, k_entry, n_sessions, range_pct, h_bars, k_exit):
    ind = indicators(df, k_entry, n_sessions, range_pct, h_bars, k_exit)
    hour = df.index.hour

    is_decision_bar = hour == 6

    cond_extreme = df["close"] < ind["entry_level"]
    cond_low_activity = ind["asian_volume"] < ind["vol_threshold"]
    cond_quiet_range = ind["asian_R"] < ind["range_threshold"]

    valid_data = (
        ind["asian_R"].notna()
        & ind["asian_C"].notna()
        & ind["asian_volume"].notna()
        & ind["vol_threshold"].notna()
        & ind["range_threshold"].notna()
    )

    entries = is_decision_bar & cond_extreme & cond_low_activity & cond_quiet_range & valid_data
    entries = entries.fillna(False)

    # Se propagan (ffill) los parámetros de la última entrada para poder evaluar,
    # barra a barra, las condiciones de salida sin usar información futura: en cada
    # barra solo se compara el close ACTUAL contra valores fijados en la barra de entrada.
    n = len(df)
    bar_pos = pd.Series(np.arange(n, dtype=float), index=df.index)

    entry_pos = bar_pos.where(entries).ffill()
    entry_C = ind["asian_C"].where(entries).ffill()
    entry_R = ind["asian_R"].where(entries).ffill()
    entry_low = ind["asian_low"].where(entries).ffill()

    has_open_ref = entry_pos.notna()
    bars_since_entry = bar_pos - entry_pos

    exit_reversion = df["close"] > entry_C
    exit_timeout = bars_since_entry >= h_bars
    exit_invalidation = df["close"] < (entry_low - k_exit * entry_R)

    exits = has_open_ref & (exit_reversion | exit_timeout | exit_invalidation)
    exits = exits.fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits