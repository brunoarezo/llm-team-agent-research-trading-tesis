import numpy as np
import pandas as pd

# Definición fija de la sesión asiática (hora de servidor). No son parámetros
# libres porque forman parte de la definición misma de "sesión asiática";
# cambiarlos cambiaría el concepto, no calibraría la estrategia.
ASIAN_START_HOUR = 0
ASIAN_END_HOUR = 7

PARAM_SPACE = {
    "atr_period": (5, 30, "int"),          # ventana del ATR (15min y diario)
    "k_sweep": (0.02, 0.2, "float"),       # múltiplo de ATR bajo el mínimo asiático para exigir barrido
    "r_max": (0.5, 2.0, "float"),          # amplitud máxima del rango asiático, en veces el ATR diario
    "session_end_hour": (9, 15, "int"),    # hora límite (servidor) para aceptar el barrido/recuperación
    "us_close_hour": (18, 23, "int"),      # hora (servidor) de cierre incondicional al final de la sesión US
}


def _session_frame(df, atr_period):
    """Construye, de forma causal, los bloques compartidos por indicators()
    y generate_signals(): ATR de 15min, ATR diario rezagado y el rango
    asiático (máximo/mínimo) calculado como máximo/mínimo acumulado dentro
    de la ventana 00:00-07:00 y congelado el resto del día."""
    idx = df.index
    hour = pd.Series(idx.hour, index=idx)
    date_key = idx.normalize()

    high = df["high"]
    low = df["low"]
    close = df["close"]

    # --- ATR(atr_period) intradía en 15min, conocido al cierre de la barra
    # anterior (se excluye la barra actual de su propio ATR). ---
    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)
    atr15 = tr.rolling(atr_period, min_periods=atr_period).mean().shift(1)

    # --- Rango asiático: máximo/mínimo acumulado SOLO dentro de 00:00-07:00,
    # congelado (forward-fill dentro del mismo día) una vez cerrada la ventana.
    # Es causal: durante la ventana solo ve lo ocurrido hasta la barra actual;
    # después de la ventana, el valor queda fijo en lo ya conocido a las 07:00.
    is_asian = hour < ASIAN_END_HOUR
    high_asian = high.where(is_asian)
    low_asian = low.where(is_asian)
    running_high = high_asian.groupby(date_key).cummax()
    running_low = low_asian.groupby(date_key).cummin()
    asian_high = running_high.groupby(date_key).ffill()
    asian_low = running_low.groupby(date_key).ffill()
    asian_range = asian_high - asian_low

    # --- ATR diario "reciente" para el filtro de compresión del rango.
    # Se calcula sobre velas diarias y se desplaza un día completo, de modo
    # que el valor usado en cualquier barra intradía del día D proviene
    # exclusivamente de días anteriores a D (nunca del día en curso). ---
    daily = df[["high", "low", "close"]].resample("D").agg(
        {"high": "max", "low": "min", "close": "last"}
    ).dropna()
    daily_prev_close = daily["close"].shift(1)
    daily_tr = pd.concat(
        [
            daily["high"] - daily["low"],
            (daily["high"] - daily_prev_close).abs(),
            (daily["low"] - daily_prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    daily_atr = daily_tr.rolling(atr_period, min_periods=atr_period).mean().shift(1)
    daily_atr_ref = daily_atr.reindex(date_key)
    daily_atr_ref.index = idx

    out = pd.DataFrame(index=idx)
    out["hour"] = hour
    out["atr15"] = atr15
    out["asian_high"] = asian_high
    out["asian_low"] = asian_low
    out["asian_range"] = asian_range
    out["daily_atr_ref"] = daily_atr_ref
    return out


def indicators(df, atr_period, k_sweep, r_max, session_end_hour, us_close_hour):
    frame = _session_frame(df, atr_period)

    sweep_threshold = frame["asian_low"] - k_sweep * frame["atr15"]
    range_limit = r_max * frame["daily_atr_ref"]

    out = pd.DataFrame(index=df.index)
    out["asian_high"] = frame["asian_high"]
    out["asian_low"] = frame["asian_low"]
    out["asian_range"] = frame["asian_range"]
    out["atr15"] = frame["atr15"]
    out["daily_atr_ref"] = frame["daily_atr_ref"]
    out["sweep_threshold"] = sweep_threshold
    out["range_limit"] = range_limit
    return out


def generate_signals(df, atr_period, k_sweep, r_max, session_end_hour, us_close_hour):
    frame = _session_frame(df, atr_period)

    hour = frame["hour"]
    asian_high = frame["asian_high"]
    asian_low = frame["asian_low"]
    asian_range = frame["asian_range"]
    atr15 = frame["atr15"]
    daily_atr_ref = frame["daily_atr_ref"]

    sweep_threshold = asian_low - k_sweep * atr15
    compression_ok = asian_range < (r_max * daily_atr_ref)
    in_entry_window = (hour >= ASIAN_END_HOUR) & (hour < session_end_hour)

    low = df["low"]
    close = df["close"]
    prev_low = low.shift(1)
    prev_close = close.shift(1)
    prev_asian_low = asian_low.shift(1)
    prev_threshold = sweep_threshold.shift(1)

    # Barrido y recuperación en la MISMA barra.
    swept_now = low < sweep_threshold
    recovered_same_bar = swept_now & (close > asian_low)

    # Barrido en la barra anterior, sin recuperación todavía en esa barra,
    # y recuperación confirmada ahora (barra siguiente).
    swept_prev = prev_low < prev_threshold
    recovered_next_bar = swept_prev & (prev_close <= prev_asian_low) & (close > asian_low)

    raw_entry = recovered_same_bar | recovered_next_bar
    entries = (raw_entry & in_entry_window & compression_ok).fillna(False)

    # Nivel de stop: mínimo de la barra que produjo el barrido que originó
    # la entrada (persiste, vía forward-fill causal, hasta la siguiente
    # entrada que lo actualice).
    stop_candidate = pd.Series(np.nan, index=df.index)
    stop_candidate[recovered_same_bar] = low[recovered_same_bar]
    stop_candidate[recovered_next_bar] = prev_low[recovered_next_bar]
    stop_candidate = stop_candidate.where(entries)
    active_stop = stop_candidate.ffill()

    target_level = asian_high

    target_hit = df["high"] >= target_level
    stop_hit = df["low"] <= active_stop
    time_stop = hour >= us_close_hour

    exits = (target_hit | stop_hit | time_stop).fillna(False)

    return entries, exits