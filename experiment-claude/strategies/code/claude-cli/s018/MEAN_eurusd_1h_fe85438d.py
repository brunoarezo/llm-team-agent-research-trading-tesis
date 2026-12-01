import pandas as pd
import numpy as np

# Horas de sesión en UTC (constantes de calendario, no son parámetros libres):
# Asiática: horas 0..7 (cerrada antes de Londres) | Apertura de Londres: 8 | Cierre de NY: 21
ASIAN_END_HOUR = 8      # última hora asiática es la 7 (mask: hour < ASIAN_END_HOUR)
LONDON_OPEN_HOUR = 8
NY_CLOSE_HOUR = 21

PARAM_SPACE = {
    "m": (1, 8, "int"),                 # barras tras la apertura de Londres para evaluar entrada
    "z": (0.2, 3.0, "float"),           # múltiplo del ATR para el umbral de retroceso
    "atr_period": (5, 40, "int"),       # ventana del rango verdadero medio
    "asian_lookback": (5, 40, "int"),   # nº de sesiones asiáticas previas para la mediana
}


def _build_causal_frame(df, atr_period, asian_lookback):
    """Construye todas las series intermedias, cada una usando solo datos
    conocidos hasta la barra actual (inclusive)."""
    close = df["close"]
    high = df["high"]
    low = df["low"]

    hour = pd.Series(df.index.hour, index=df.index)
    date_keys = pd.Series(df.index.date, index=df.index)

    # --- ATR causal (usa shift(1), ventana rolling terminada en la barra actual) ---
    prev_close = close.shift(1)
    tr = pd.concat(
        [(high - low), (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()

    # --- Rango asiático "en construcción": cummax/cummin SOLO dentro de la
    # sesión asiática de cada día, congelado (ffill) una vez cerrada esa
    # sesión. En ninguna fila usa datos posteriores a esa fila. ---
    is_asian = hour < ASIAN_END_HOUR
    high_asian_only = high.where(is_asian)
    low_asian_only = low.where(is_asian)

    running_asian_high = high_asian_only.groupby(date_keys).cummax()
    running_asian_low = low_asian_only.groupby(date_keys).cummin()

    # ffill dentro de cada día: solo propaga hacia adelante valores ya conocidos
    asian_high_frozen = running_asian_high.groupby(date_keys).ffill()
    asian_low_frozen = running_asian_low.groupby(date_keys).ffill()
    asian_range = asian_high_frozen - asian_low_frozen

    # --- Rango asiático diario "cerrado" (un valor por día, agregando solo
    # horas asiáticas) para construir la mediana histórica de sesiones
    # PREVIAS mediante shift(1); nunca depende del día en curso. ---
    daily_high = high_asian_only.groupby(date_keys).max()
    daily_low = low_asian_only.groupby(date_keys).min()
    daily_asian_range = daily_high - daily_low

    daily_asian_range_prev_median = (
        daily_asian_range.shift(1)
        .rolling(asian_lookback, min_periods=asian_lookback)
        .median()
    )
    asian_range_median_prev = date_keys.map(daily_asian_range_prev_median)

    # --- Precio de apertura de Londres: solo se fija en la barra de esa
    # hora y se mantiene (ffill) el resto del día; se reinicia cada día
    # mediante groupby, sin usar datos futuros. ---
    london_open_raw = close.where(hour == LONDON_OPEN_HOUR)
    london_open_price = london_open_raw.groupby(date_keys).ffill()

    price_diff = close - london_open_price  # retorno (en precio) desde la apertura de Londres

    out = pd.DataFrame(
        {
            "hour": hour,
            "atr": atr,
            "asian_range": asian_range,
            "asian_range_median_prev": asian_range_median_prev,
            "london_open_price": london_open_price,
            "price_diff": price_diff,
        },
        index=df.index,
    )
    return out


def indicators(df, m, z, atr_period, asian_lookback):
    frame = _build_causal_frame(df, atr_period, asian_lookback)
    entry_hour = LONDON_OPEN_HOUR + m

    frame["entry_hour"] = entry_hour
    frame["retrace_threshold"] = z * frame["atr"]
    frame["cond_retrace_strength"] = frame["price_diff"].abs() - frame["retrace_threshold"]
    frame["cond_asian_flat_gap"] = frame["asian_range_median_prev"] - frame["asian_range"]

    return frame[
        [
            "atr",
            "asian_range",
            "asian_range_median_prev",
            "london_open_price",
            "price_diff",
            "retrace_threshold",
            "cond_retrace_strength",
            "cond_asian_flat_gap",
        ]
    ]


def generate_signals(df, m, z, atr_period, asian_lookback):
    frame = _build_causal_frame(df, atr_period, asian_lookback)
    hour = frame["hour"]

    entry_hour = LONDON_OPEN_HOUR + m

    is_entry_bar = hour == entry_hour
    cond_retrace = (frame["price_diff"] < 0) & (
        frame["price_diff"].abs() > z * frame["atr"]
    )
    cond_asian_flat = frame["asian_range"] < frame["asian_range_median_prev"]

    entries = (is_entry_bar & cond_retrace & cond_asian_flat).fillna(False)

    recovered = frame["price_diff"] >= 0
    window_active = (hour > entry_hour) & (hour <= NY_CLOSE_HOUR)
    is_ny_close_bar = hour == NY_CLOSE_HOUR

    exits = (is_ny_close_bar | (recovered & window_active)).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits