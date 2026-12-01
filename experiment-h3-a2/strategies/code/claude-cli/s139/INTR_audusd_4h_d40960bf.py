import numpy as np
import pandas as pd

PARAM_SPACE = {
    "mom_n": (3, 30, "int"),
    "umbral_mom": (-0.05, 0.0, "float"),
    "hold_bars": (2, 12, "int"),
    "hora_entrada": (0.0, 24.0, "float"),
    "hora_salida": (0.0, 24.0, "float"),
}


def _nearest_available_hour(available_hours, target_hour):
    """Mapea un parámetro continuo de hora (0-24) a la hora de barra realmente
    presente en el índice del dataframe, usando distancia circular (0h y 24h
    son la misma hora). Es una propiedad estructural de la granularidad de los
    datos (qué horas existen), no información futura de precios."""
    target = target_hour % 24.0
    best_h = available_hours[0]
    best_dist = 24.0
    for h in available_hours:
        dist = abs(h - target)
        dist = min(dist, 24.0 - dist)
        if dist < best_dist:
            best_dist = dist
            best_h = h
    return best_h


def indicators(df, mom_n, umbral_mom, hold_bars, hora_entrada, hora_salida):
    close = df["close"]

    # Retorno acumulado (momentum) de las últimas mom_n barras, causal.
    momentum = close.pct_change(mom_n)

    dow = pd.Series(df.index.dayofweek, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    available_hours = sorted(pd.unique(df.index.hour))
    entry_hour_target = _nearest_available_hour(available_hours, hora_entrada)
    exit_hour_target = _nearest_available_hour(available_hours, hora_salida)

    out = pd.DataFrame(index=df.index)
    out["momentum"] = momentum
    out["dayofweek"] = dow.astype(float)
    out["hour"] = hour.astype(float)
    out["entry_hour_target"] = float(entry_hour_target)
    out["exit_hour_target"] = float(exit_hour_target)
    return out


def generate_signals(df, mom_n, umbral_mom, hold_bars, hora_entrada, hora_salida):
    ind = indicators(df, mom_n, umbral_mom, hold_bars, hora_entrada, hora_salida)

    dow = df.index.dayofweek
    hour = df.index.hour
    entry_hour_target = ind["entry_hour_target"].iloc[0]
    exit_hour_target = ind["exit_hour_target"].iloc[0]

    is_thursday_entry_bar = (dow == 3) & (hour == entry_hour_target)
    mom_condition = (ind["momentum"] < umbral_mom).fillna(False)

    entries = pd.Series(is_thursday_entry_bar, index=df.index) & mom_condition
    entries = entries.fillna(False)

    is_friday_exit_bar = pd.Series((dow == 4) & (hour == exit_hour_target), index=df.index)

    # Salida forzada tras hold_bars barras desde la última entrada, calculada
    # de forma puramente causal (solo mira hacia atrás).
    n = len(df)
    idx_pos = np.arange(n)
    entry_pos = np.where(entries.values, idx_pos, np.nan)
    last_entry_pos = pd.Series(entry_pos, index=df.index).ffill()
    bars_since_entry = idx_pos - last_entry_pos.values  # NaN antes de la 1a entrada

    hold_exit = bars_since_entry >= hold_bars
    hold_exit = pd.Series(np.where(np.isnan(bars_since_entry), False, hold_exit), index=df.index)

    exits = (is_friday_exit_bar | hold_exit).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits