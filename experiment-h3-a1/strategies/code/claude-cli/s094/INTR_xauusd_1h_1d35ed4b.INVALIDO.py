import pandas as pd
import numpy as np

# Estrategia: Continuación de la ruptura de rango asiático del oro en la
# apertura de Londres (xauusd, 1h)
#
# Constantes de sesión (no se optimizan, son la definición del setup):
#   - Sesión asiática: 00:00 a 07:00 (hora del índice, se asume GMT)
#   - Ventana de ruptura: desde el fin de la sesión asiática, vent_n barras
#   - Salida de sesión: cierre de la barra de las 16:00 (cierre de Londres)
#   - hold_max: límite de barras en posición como red de seguridad

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),        # periodo del ATR
    "vent_n": (2, 12, "int"),       # nº de barras tras el fin de Asia para buscar la ruptura
    "rango_min": (0.05, 0.9, "float"),  # amplitud mínima del rango asiático (en ATR)
    "rango_max": (1.0, 5.0, "float"),   # amplitud máxima del rango asiático (en ATR)
    "stop_atr": (0.2, 3.0, "float"),    # distancia del stop bajo el máximo asiático (en ATR)
}

_ASIA_INI = 0     # hora de inicio de la sesión asiática
_ASIA_FIN = 7     # hora de fin de la sesión asiática (exclusiva)
_HORA_SALIDA = 16 # hora de cierre forzado (cierre de Londres / NY temprano)
_HOLD_MAX = 24    # nº máximo de barras en posición (red de seguridad)


def _build_base(df, atr_n):
    idx = df.index
    hour = idx.hour
    day = idx.normalize()

    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    asian_mask = (hour >= _ASIA_INI) & (hour < _ASIA_FIN)
    high_masked = df["high"].where(asian_mask)
    low_masked = df["low"].where(asian_mask)

    # cummax/cummin dentro de cada día: al llegar la hora de fin de Asia queda
    # fijado el máximo/mínimo definitivo de la sesión, y se mantiene
    # (forward-fill causal) durante el resto del día. Nunca usa barras futuras.
    asian_high = high_masked.groupby(day).cummax()
    asian_low = low_masked.groupby(day).cummin()

    range_atr = (asian_high - asian_low) / atr

    return hour, day, atr, asian_high, asian_low, range_atr


def indicators(df, atr_n, vent_n, rango_min, rango_max, stop_atr):
    hour, day, atr, asian_high, asian_low, range_atr = _build_base(df, atr_n)

    stop_level = asian_high - stop_atr * atr

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["asian_high"] = asian_high
    out["asian_low"] = asian_low
    out["range_atr"] = range_atr
    out["stop_level"] = stop_level
    out["hour"] = hour.values
    return out


def generate_signals(df, atr_n, vent_n, rango_min, rango_max, stop_atr):
    hour, day, atr, asian_high, asian_low, range_atr = _build_base(df, atr_n)

    window_mask = (hour >= _ASIA_FIN) & (hour < _ASIA_FIN + vent_n)
    breakout = df["close"] > asian_high
    range_ok = (range_atr >= rango_min) & (range_atr <= rango_max)

    raw_entry = (window_mask & breakout & range_ok).fillna(False)

    # una sola entrada por día: nos quedamos con la primera barra True del día
    entries = raw_entry & (raw_entry.groupby(day).cumsum() == 1)
    entries = entries.fillna(False).astype(bool)

    # --- salidas ---
    exit_hour_signal = pd.Series(hour == _HORA_SALIDA, index=df.index)

    stop_level = asian_high - stop_atr * atr
    stop_signal = ((hour >= _ASIA_FIN) & (df["close"] < stop_level)).fillna(False)

    positions = np.arange(len(df))
    entry_pos = pd.Series(
        np.where(entries.values, positions, np.nan), index=df.index
    ).ffill()
    bars_since_entry = positions - entry_pos.values
    forced_exit = pd.Series(
        entry_pos.notna().values & (bars_since_entry >= _HOLD_MAX), index=df.index
    )

    exits = (exit_hour_signal | stop_signal | forced_exit).fillna(False).astype(bool)

    return entries, exits